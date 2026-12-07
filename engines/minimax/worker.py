"""MiniMax cloud TTS worker (T2A v2, standard library only). Same line-delimited JSON protocol as the local engines.

The server adds the API key to each request as "api_key"; it is never written to disk by this worker.
"""
import json, os, sys, time, traceback, urllib.error, urllib.request, wave

PROTO = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

HOSTS = {"global": "https://api.minimax.io", "china": "https://api.minimaxi.com"}
SR = 32000


def call(req, path, body):
    host = HOSTS.get(req.get("region", "global"), HOSTS["global"])
    r = urllib.request.Request(host + path, data=json.dumps(body).encode(), method="POST",
                               headers={"Authorization": f"Bearer {req['api_key']}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=180) as resp:
            d = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"MiniMax HTTP {e.code}: {e.read().decode(errors='replace')[:300]}") from None
    br = d.get("base_resp") or {}
    if br.get("status_code", 0) != 0:
        raise RuntimeError(f"MiniMax error {br.get('status_code')}: {br.get('status_msg')}")
    return d


def voices(req):
    d = call(req, "/v1/get_voice", {"voice_type": "all"})
    out, info = [], {}
    for kind in ("system_voice", "voice_cloning", "voice_generation"):
        for v in d.get(kind) or []:
            vid = v["voice_id"]
            desc = v.get("description") or []
            out.append(vid)
            info[vid] = {"name": v.get("voice_name") or vid.replace("_", " "),
                         "summary": " · ".join([{"system_voice": "system", "voice_cloning": "your clone",
                                                 "voice_generation": "your designed voice"}[kind]]
                                               + (desc if isinstance(desc, list) else [str(desc)]))}
    return {"ok": True, "voices": out, "voice_info": info}


def num(req, k, default, cast=float):
    try:
        return cast(float(req.get(k, default)))
    except (TypeError, ValueError):
        return default


def handle(req):
    if req.get("cmd") == "voices":
        return voices(req)
    voice = (req.get("custom_voice_id") or "").strip() or req["voice"]
    vs = {"voice_id": voice, "speed": num(req, "speed", 1.0), "vol": num(req, "vol", 1.0),
          "pitch": num(req, "pitch", 0, int)}
    if req.get("emotion", "auto") != "auto":
        vs["emotion"] = req["emotion"]
    body = {"model": req.get("model", "speech-2.8-hd"), "text": req["text"], "stream": False,
            "voice_setting": vs, "output_format": "hex",
            "audio_setting": {"sample_rate": SR, "format": "pcm", "channel": 1}}
    lb = req.get("language_boost", "auto")
    if lb not in ("", "none"):
        body["language_boost"] = lb
    vm = {k: num(req, f"modify_{k}", 0, int) for k in ("pitch", "intensity", "timbre")}
    fx = req.get("sound_effect", "none")
    if any(vm.values()) or fx != "none":
        body["voice_modify"] = {**vm, **({"sound_effects": fx} if fx != "none" else {})}
    t = time.time()
    d = call(req, "/v1/t2a_v2", body)
    pcm = bytes.fromhex(d["data"]["audio"])
    with wave.open(req["out_path"], "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm)
    return {"ok": True, "path": req["out_path"], "seconds": round(time.time() - t, 2),
            "duration": round(len(pcm) / 2 / SR, 2), "characters": (d.get("extra_info") or {}).get("usage_characters")}


PROTO.write(json.dumps({"ready": True}) + "\n")
for line in sys.stdin:
    if not line.strip():
        continue
    try:
        reply = handle(json.loads(line))
    except Exception as e:
        traceback.print_exc()
        reply = {"ok": False, "error": str(e) if isinstance(e, RuntimeError) else f"{type(e).__name__}: {e}"}
    PROTO.write(json.dumps(reply) + "\n")
