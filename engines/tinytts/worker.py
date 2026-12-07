"""TinyTTS (1.6M params) worker — line-delimited JSON on stdin/stdout, run inside this engine's .venv."""
import json, os, sys, time, traceback

PROTO = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

import soundfile as sf
from tiny_tts import TinyTTS

T = TinyTTS(device="cpu")


def handle(req):
    t = time.time()
    T.speak(req["text"], output_path=req["out_path"], speaker=req.get("voice") or "MALE",
            speed=float(req.get("speed", 1.0)), use_advanced_normalization=True)
    return {"ok": True, "path": req["out_path"], "seconds": round(time.time() - t, 2),
            "duration": round(sf.info(req["out_path"]).duration, 2)}


PROTO.write(json.dumps({"ready": True}) + "\n")
for line in sys.stdin:
    if not line.strip():
        continue
    try:
        reply = handle(json.loads(line))
    except Exception as e:
        traceback.print_exc()
        reply = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    PROTO.write(json.dumps(reply) + "\n")
