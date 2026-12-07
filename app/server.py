# /// script
# requires-python = ">=3.11"
# dependencies = ["fastapi>=0.110", "uvicorn>=0.29", "python-multipart>=0.0.9"]
# ///
"""all_tts — one UI for many local TTS engines.

Each engine lives in engines/<id>/ with its own uv venv, an engine.json manifest and a worker.py
that speaks line-delimited JSON. The server keeps one warm worker per engine.
"""
import json
import os
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
ENGINES = ROOT / "engines"
OUTPUT = ROOT / "output"
VOICES = ROOT / "voices"  # saved clone references, per engine
SECRETS = ROOT / "secrets.json"  # API keys for cloud engines (git-ignored, never sent to the browser)
OUTPUT.mkdir(exist_ok=True)
VOICES.mkdir(exist_ok=True)


def _secrets():
    try:
        return json.loads(SECRETS.read_text())
    except (OSError, ValueError):
        return {}


def api_key(m):
    """Key for a cloud engine: the one saved in the Models panel, else its environment variable."""
    spec = m.get("api_key")
    if not spec:
        return None
    return _secrets().get(m["id"]) or os.environ.get(spec.get("env", ""), "")

app = FastAPI(title="all_tts")


@app.middleware("http")
async def no_cache(request, call_next):
    resp = await call_next(request)
    if not request.url.path.startswith("/audio/"):
        resp.headers["Cache-Control"] = "no-store"  # always serve the latest UI
    return resp


def slug(s, n=40):
    return re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower()[:n] or "x"


def manifests():
    out = {}
    for f in sorted(ENGINES.glob("*/engine.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        py = f.parent / m["python"]
        if not py.exists() and os.name == "nt":  # Windows venvs keep python in Scripts/
            py = f.parent / ".venv" / "Scripts" / "python.exe"
        m["_py"] = str(py)
        m["installed"] = py.exists() and not (f.parent / ".installing").exists()
        out[m["id"]] = m
    return out


def worker_profile(m, req=None):
    """Which environment the worker runs in. Engines with a GPU build of PyTorch can keep a fast CPU-only
    PyTorch next to it (manifest "cpu_env", e.g. PYTHONPATH=.torch-cpu); picking Run on = cpu restarts the
    worker with that, since one PyTorch build can't be fast on both."""
    if (req or {}).get("device") == "cpu" and m.get("cpu_env"):
        return "cpu"
    return "default"


def worker_env(engine_dir: Path, m: dict, profile: str):
    env = dict(os.environ)
    extra = dict(m.get("worker_env", {}))
    if profile == "cpu":
        extra.update(m.get("cpu_env", {}))
    for k, v in extra.items():
        if k == "PYTHONPATH":
            p = engine_dir / v
            if not p.exists():
                continue  # no CPU-only PyTorch installed: the main build runs on CPU instead
            v = str(p)
        env[k] = str(v)
    return env


class Worker:
    def __init__(self, engine_dir: Path, manifest: dict, profile: str = "default"):
        self.lock = threading.Lock()
        self.profile = profile
        self.proc = subprocess.Popen(
            [manifest["_py"], str(engine_dir / manifest["worker"])],
            cwd=engine_dir, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
            env=worker_env(engine_dir, manifest, profile),
        )
        first = self.proc.stdout.readline()
        if not first:
            raise RuntimeError("worker failed to start (see server log)")

    def call(self, req):
        with self.lock:
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("worker crashed (see server log)")
        return json.loads(line)

    def alive(self):
        return self.proc.poll() is None


_workers: dict[str, Worker] = {}
_wlock = threading.Lock()


def worker_for(eid, req=None):
    m = manifests().get(eid)
    if not m or not m["installed"]:
        raise HTTPException(404, f"engine {eid} not installed")
    profile = worker_profile(m, req)
    with _wlock:
        w = _workers.get(eid)
        if w is not None and w.alive() and req is not None and w.profile != profile:
            with w.lock:  # wait for a running job, then free its RAM / VRAM before loading the other build
                w.proc.kill()
            w = None
        if w is None or not w.alive():
            w = _workers[eid] = Worker(ENGINES / eid, m, profile)
    return w


# ---- install / uninstall engines (runs engines/<id>/install.sh, log in install.log) ----
_jobs: dict[str, dict] = {}


_size_cache: dict[str, tuple[float, int]] = {}


def _sizes_cached(d: Path, ttl=60):
    """(weights MB, python env MB). Walking big venvs takes seconds on Windows, so keep a recent figure."""
    hit = _size_cache.get(d.name)
    if hit and time.time() - hit[0] < ttl and not (d / ".installing").exists():
        return hit[1]
    sizes = (_dir_mb(d / "models"), _dir_mb(d / ".venv") + _dir_mb(d / ".torch-cpu") + _dir_mb(d / "llama-vulkan"))
    _size_cache[d.name] = (time.time(), sizes)
    return sizes


def _dir_mb(path: Path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return round(total / 1e6)


def _size_mb(d: Path):
    return _dir_mb(d / ".venv") + _dir_mb(d / "models")


def _stop_worker(eid):
    with _wlock:
        w = _workers.pop(eid, None)
    if w and w.alive():
        w.proc.kill()
        w.proc.wait()


def _run_install(eid):
    d = ENGINES / eid
    flag = d / ".installing"
    flag.touch()
    try:
        with (d / "install.log").open("w") as log:
            bash = shutil.which("bash") or "bash"  # Git Bash / WSL bash on Windows
            r = subprocess.run([bash, "install.sh"], cwd=d, stdout=log, stderr=subprocess.STDOUT)
        _jobs[eid]["state"] = "done" if r.returncode == 0 else "failed"
    except Exception as e:
        (d / "install.log").open("a").write(f"\n{e}\n")
        _jobs[eid]["state"] = "failed"
    finally:
        flag.unlink(missing_ok=True)


@app.post("/api/engines/{eid}/install")
def install_engine(eid: str):
    if eid not in manifests() or not (ENGINES / eid / "install.sh").exists():
        raise HTTPException(404, "unknown engine")
    if _jobs.get(eid, {}).get("state") == "running":
        raise HTTPException(409, "already installing")
    _stop_worker(eid)
    _size_cache.pop(eid, None)
    _jobs[eid] = {"state": "running"}
    threading.Thread(target=_run_install, args=(eid,), daemon=True).start()
    return {"ok": True}


@app.get("/api/engines/{eid}/install")
def install_status(eid: str):
    log = ENGINES / eid / "install.log"
    tail = log.read_text(errors="replace")[-4000:] if log.exists() else ""
    return {"state": _jobs.get(eid, {}).get("state"), "log": tail}


@app.delete("/api/engines/{eid}")
def uninstall_engine(eid: str, models: bool = True):
    """Remove the engine's venv (and downloaded model weights). Code, saved voices and clips stay."""
    if eid not in manifests():
        raise HTTPException(404, "unknown engine")
    if _jobs.get(eid, {}).get("state") == "running":
        raise HTTPException(409, "installation in progress")
    _stop_worker(eid)
    before = _size_mb(ENGINES / eid)
    for sub in [".venv", ".torch-cpu", "llama-vulkan"] + (["models"] if models else []):
        shutil.rmtree(ENGINES / eid / sub, ignore_errors=True)
    (ENGINES / eid / "install.log").unlink(missing_ok=True)
    _size_cache.pop(eid, None)
    return {"ok": True, "freed_mb": before - _size_mb(ENGINES / eid)}


@app.get("/api/engines")
def engines():
    ms = manifests()
    for eid, m in ms.items():
        m["loaded"] = eid in _workers and _workers[eid].alive()
        m["job"] = _jobs.get(eid, {}).get("state")
        m["models_mb"], m["env_mb"] = _sizes_cached(ENGINES / eid)
        m["size_mb"] = m["models_mb"] + m["env_mb"]
        m["saved_voices"] = sorted(p.stem for p in (VOICES / eid).glob("*.wav")) if (VOICES / eid).exists() else []
        if m.get("api_key"):
            m["has_key"] = bool(api_key(m))
    return [{k: v for k, v in m.items() if k != "_py"} for m in ms.values()]


@app.put("/api/engines/{eid}/key")
def set_key(eid: str, body: dict):
    """Save (or with an empty key, forget) a cloud engine's API key in secrets.json."""
    m = manifests().get(eid)
    if not m or not m.get("api_key"):
        raise HTTPException(404, "engine has no API key")
    s = _secrets()
    key = str(body.get("key", "")).strip()
    if key:
        s[eid] = key
    else:
        s.pop(eid, None)
    SECRETS.write_text(json.dumps(s, indent=2))
    return {"ok": True, "has_key": bool(api_key(m))}


@app.get("/api/engines/{eid}/voices")
def live_voices(eid: str):
    """Ask a cloud engine's worker for the account's current voice list (falls back to the manifest's)."""
    m = manifests().get(eid)
    if not m or not m.get("dynamic_voices"):
        raise HTTPException(404, "engine has no live voice list")
    key = api_key(m)
    if not key:
        raise HTTPException(400, f"Set your {m['api_key'].get('label', m['label'] + ' API key')} in ⚙︎ Models first")
    reply = worker_for(eid).call({"cmd": "voices", "api_key": key})
    if not reply.get("ok"):
        raise HTTPException(502, reply.get("error", "could not list voices"))
    return {"voices": reply["voices"], "voice_info": reply.get("voice_info", {})}


@app.post("/api/generate")
def generate(
    engine: str = Form(...),
    text: str = Form(...),
    mode: str = Form("preset"),
    voice: str = Form(""),
    saved_voice: str = Form(""),
    save_as: str = Form(""),
    normalize: bool = Form(False),
    options: str = Form("{}"),
    design: str = Form("{}"),
    ref_audio: UploadFile | None = File(None),
):
    text = text.strip()
    if not text:
        raise HTTPException(400, "Text is empty")
    now = datetime.now()
    day = OUTPUT / engine / now.strftime("%Y-%m-%d")
    day.mkdir(parents=True, exist_ok=True)
    desc = json.loads(design or "{}").get("description", "")
    tag = {"preset": voice, "clone": saved_voice or save_as or "clone",
           "design": save_as or desc or "custom"}.get(mode, mode)
    base = f"{engine}_{now.strftime('%Y-%m-%d_%H-%M-%S')}_{mode}-{slug(tag, 24)}"
    stem, i = base, 1
    while (day / f"{stem}.wav").exists():
        i += 1
        stem = f"{base}_{i}"
    out = day / f"{stem}.wav"

    req = {"text": text, "mode": mode, "voice": voice, "normalize": normalize, "out_path": str(out),
           **json.loads(options or "{}")}
    vdir = VOICES / engine
    if mode == "clone":
        vdir.mkdir(parents=True, exist_ok=True)
        if ref_audio is not None and ref_audio.filename:
            name = slug(save_as or Path(ref_audio.filename).stem)
            ref = vdir / f"{name}{Path(ref_audio.filename).suffix.lower() or '.wav'}"
            with ref.open("wb") as f:
                shutil.copyfileobj(ref_audio.file, f)
            if ref.suffix != ".wav":  # normalise any upload/recording to wav
                wav = ref.with_suffix(".wav")
                if shutil.which("ffmpeg"):  # Windows / Linux
                    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(ref), "-ac", "1", "-ar", "24000", str(wav)]
                else:  # macOS built-in
                    cmd = ["afconvert", "-f", "WAVE", "-d", "LEI16@24000", "-c", "1", str(ref), str(wav)]
                try:
                    r = subprocess.run(cmd, capture_output=True)
                except FileNotFoundError:
                    r = subprocess.CompletedProcess(cmd, 1)
                ref.unlink(missing_ok=True)
                if r.returncode:
                    raise HTTPException(400, "Could not read that audio file")
                ref = wav
        elif saved_voice:
            ref = vdir / f"{saved_voice}.wav"
        else:
            raise HTTPException(400, "Upload, record or pick a reference voice to clone")
        if not ref.exists():
            raise HTTPException(404, "Reference voice not found")
        req["ref_path"] = str(ref)
    elif mode == "design":
        d = json.loads(design or "{}")
        if not d.get("description"):
            raise HTTPException(400, "Describe the voice you want")
        req["design"] = d
        vdir.mkdir(parents=True, exist_ok=True)
        req["design_voice_path"] = str(vdir / f"{slug(save_as or d['description'], 30)}.wav")

    m = manifests().get(engine) or {}
    if m.get("api_key"):
        key = api_key(m)
        if not key:
            raise HTTPException(400, f"Set your {m['api_key'].get('label', m['label'] + ' API key')} in ⚙︎ Models first")
        req["api_key"] = key
    with _active_lock:  # keep this folder while the clip is being made (History deletes tidy empty folders)
        _active[day] = _active.get(day, 0) + 1
    try:
        day.mkdir(parents=True, exist_ok=True)
        reply = worker_for(engine, req).call(req)
        if not reply.get("ok"):
            raise HTTPException(500, reply.get("error", "generation failed"))
        meta = {"engine": engine, "created": now.isoformat(timespec="seconds"), "file": out.name,
                **{k: v for k, v in req.items() if k not in ("out_path", "api_key")}, **reply}
        out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    finally:
        with _active_lock:
            _active[day] -= 1
            if not _active[day]:
                del _active[day]
    return item(out)


_active: dict[Path, int] = {}  # output folders a running generation will write into
_active_lock = threading.Lock()


def _in_use(d: Path):
    return any(a == d or d in a.parents for a in _active)


def item(wav: Path):
    meta_f = wav.with_suffix(".json")
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}
    rel = wav.relative_to(OUTPUT).as_posix()
    return {"id": rel, "url": f"/audio/{rel}", "file": wav.name, "engine": meta.get("engine", wav.parts[-3]),
            "text": meta.get("text", ""), "mode": meta.get("mode", ""), "voice": meta.get("voice", ""),
            "created": meta.get("created", ""), "duration": meta.get("duration"), "seconds": meta.get("seconds"),
            "device": ("GPU" if str(meta.get("device", "")).startswith(("cuda", "vulkan", "gpu")) else "CPU") if meta.get("device") else ""}


PRESETS = ROOT / "presets"  # saved parameter snapshots, one JSON file per engine
PRESETS.mkdir(exist_ok=True)


def _presets_file(engine):
    if engine not in manifests():
        raise HTTPException(404, "unknown engine")
    return PRESETS / f"{engine}.json"


def _read_presets(engine):
    f = _presets_file(engine)
    return json.loads(f.read_text()) if f.exists() else []


@app.get("/api/presets/{engine}")
def list_presets(engine: str):
    return _read_presets(engine)


@app.post("/api/presets/{engine}")
def save_preset(engine: str, preset: dict):
    name = str(preset.get("name", "")).strip()
    if not name:
        raise HTTPException(400, "Give the snapshot a name")
    preset = {"name": name[:60], "saved": datetime.now().isoformat(timespec="seconds"),
              "settings": preset.get("settings", {})}
    items = [p for p in _read_presets(engine) if p["name"].lower() != name.lower()]  # same name = overwrite
    items.append(preset)
    items.sort(key=lambda p: p["name"].lower())
    _presets_file(engine).write_text(json.dumps(items, indent=2))
    return preset


@app.delete("/api/presets/{engine}/{name}")
def delete_preset(engine: str, name: str):
    items = [p for p in _read_presets(engine) if p["name"] != name]
    _presets_file(engine).write_text(json.dumps(items, indent=2))
    return {"ok": True}


@app.patch("/api/presets/{engine}/{name}")
def rename_preset(engine: str, name: str, body: dict):
    new = str(body.get("new_name", "")).strip()[:60]
    if not new:
        raise HTTPException(400, "Give a new name")
    items = _read_presets(engine)
    if any(p["name"].lower() == new.lower() and p["name"] != name for p in items):
        raise HTTPException(409, f"A snapshot called “{new}” already exists")
    for p in items:
        if p["name"] == name:
            p["name"] = new
    items.sort(key=lambda p: p["name"].lower())
    _presets_file(engine).write_text(json.dumps(items, indent=2))
    return {"ok": True, "name": new}


def _voice_path(engine, name):
    if engine not in manifests():
        raise HTTPException(404, "unknown engine")
    p = (VOICES / engine / f"{name}.wav").resolve()
    if (VOICES / engine).resolve() != p.parent:
        raise HTTPException(400, "bad name")
    return p


@app.delete("/api/voices/{engine}/{name}")
def delete_voice(engine: str, name: str):
    _voice_path(engine, name).unlink(missing_ok=True)
    return {"ok": True}


@app.patch("/api/voices/{engine}/{name}")
def rename_voice(engine: str, name: str, body: dict):
    src = _voice_path(engine, name)
    new = slug(str(body.get("new_name", "")))
    dst = _voice_path(engine, new)
    if not src.exists():
        raise HTTPException(404, "voice not found")
    if dst.exists() and dst != src:
        raise HTTPException(409, f"A voice called “{new}” already exists")
    src.rename(dst)
    items = _read_presets(engine)  # keep snapshots pointing at the renamed voice
    for p in items:
        if p.get("settings", {}).get("saved_voice") == name:
            p["settings"]["saved_voice"] = new
    if items:
        _presets_file(engine).write_text(json.dumps(items, indent=2))
    return {"ok": True, "name": new}


@app.get("/api/history")
def history(limit: int = 60):
    files = sorted(OUTPUT.glob("*/*/*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
    return [item(f) for f in files]


@app.delete("/api/history")
def clear_history():
    """Delete every generated clip (all models). Saved voices and snapshots are kept."""
    n = len(list(OUTPUT.glob("*/*/*.wav")))
    with _active_lock:
        for d in OUTPUT.iterdir():
            if not d.is_dir():
                d.unlink()
            elif not _in_use(d):
                shutil.rmtree(d)
            else:  # a clip is being made in here: empty the folders but keep them
                for day in d.iterdir():
                    if day.is_dir() and _in_use(day):
                        for f in day.iterdir():
                            f.unlink(missing_ok=True) if f.is_file() else shutil.rmtree(f)
                    else:
                        shutil.rmtree(day) if day.is_dir() else day.unlink()
    return {"ok": True, "deleted": n}


@app.delete("/api/history/{rel:path}")
def delete(rel: str):
    p = (OUTPUT / rel).resolve()
    if OUTPUT.resolve() not in p.parents or p.suffix != ".wav":
        raise HTTPException(400, "bad path")
    p.unlink(missing_ok=True)
    p.with_suffix(".json").unlink(missing_ok=True)
    with _active_lock:
        for d in (p.parent, p.parent.parent):  # tidy empty date/engine folders (not ones a clip is being made in)
            if d != OUTPUT and d.exists() and not _in_use(d) and not any(d.iterdir()):
                d.rmdir()
    return {"ok": True}


@app.post("/api/reveal/{rel:path}")
def reveal(rel: str):
    p = (OUTPUT / rel).resolve()
    if OUTPUT.resolve() in p.parents and p.exists():
        if os.name == "nt":
            subprocess.run(["explorer", f"/select,{p}"])
        else:
            subprocess.run(["open", "-R", str(p)])
    return {"ok": True}


@app.get("/audio/{rel:path}")
def audio(rel: str):
    p = (OUTPUT / rel).resolve()
    if OUTPUT.resolve() not in p.parents or not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="audio/wav")


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")

if __name__ == "__main__":
    import os
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 7860)))
