"""ElevenLabs cloud TTS worker (standard library only). Same line-delimited JSON protocol as the local engines.

The server adds the API key to each request as "api_key"; it is never written to disk by this worker.
"""
import json, os, sys, time, traceback, urllib.error, urllib.request, wave

PROTO = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

API = "https://api.elevenlabs.io"
SR = 24000  # pcm_24000 is available on every plan; we wrap it into a WAV ourselves


def call(method, path, key, body=None, query=""):
    req = urllib.request.Request(API + path + query, method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"xi-api-key": key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        msg = e.read().decode(errors="replace")
        try:
            d = json.loads(msg).get("detail", msg)
            msg = d.get("message", d) if isinstance(d, dict) else d
        except ValueError:
            pass
        raise RuntimeError(f"ElevenLabs {e.code}: {msg}") from None


def voices(req):
    out, info, token = [], {}, None
    while True:
        q = "?page_size=100" + (f"&next_page_token={token}" if token else "")
        d = json.loads(call("GET", "/v2/voices", req["api_key"], query=q))
        for v in d.get("voices", []):
            lab = v.get("labels") or {}
            out.append(v["voice_id"])
            info[v["voice_id"]] = {"name": v.get("name", v["voice_id"]), "gender": lab.get("gender"),
                                   "language": lab.get("language") or lab.get("accent"),
                                   "summary": " · ".join(x for x in (v.get("category"), lab.get("age"), lab.get("accent"),
                                                                     lab.get("descriptive") or lab.get("description"),
                                                                     lab.get("use_case")) if x)}
        token = d.get("next_page_token")
        if not d.get("has_more") or not token:
            break
    return {"ok": True, "voices": out, "voice_info": info}


def num(req, k, default):
    try:
        return float(req.get(k, default))
    except (TypeError, ValueError):
        return default


def handle(req):
    if req.get("cmd") == "voices":
        return voices(req)
    voice = (req.get("custom_voice_id") or "").strip() or req["voice"]
    model = req.get("model_id", "eleven_multilingual_v2")
    body = {"text": req["text"], "model_id": model,
            "voice_settings": {"stability": num(req, "stability", 0.5),
                               "similarity_boost": num(req, "similarity_boost", 0.75),
                               "style": num(req, "style", 0.0),
                               "use_speaker_boost": req.get("speaker_boost", "on") == "on",
                               "speed": num(req, "speed", 1.0)},
            "apply_text_normalization": req.get("text_normalization", "auto")}
    lang = req.get("language_code", "auto")
    if lang and lang != "auto":
        body["language_code"] = lang
    seed = str(req.get("seed", "")).strip()
    if seed.isdigit():
        body["seed"] = int(seed)
    t = time.time()
    pcm = call("POST", f"/v1/text-to-speech/{voice}", req["api_key"], body, f"?output_format=pcm_{SR}")
    with wave.open(req["out_path"], "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm)
    return {"ok": True, "path": req["out_path"], "seconds": round(time.time() - t, 2),
            "duration": round(len(pcm) / 2 / SR, 2), "voice_id": voice}


PROTO.write(json.dumps({"ready": True}) + "\n")
for line in sys.stdin:
    if not line.strip():
        continue
    try:
        reply = handle(json.loads(line))
    except Exception as e:
        traceback.print_exc()
        reply = {"ok": False, "error": f"{type(e).__name__}: {e}" if not isinstance(e, RuntimeError) else str(e)}
    PROTO.write(json.dumps(reply) + "\n")
