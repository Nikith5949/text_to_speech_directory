"""VelvetVoice worker: reads one JSON request per line on stdin, writes one JSON reply per line on stdout.

Run by the all_tts server inside this engine's own .venv so every model keeps its own dependencies.
"""
import json
import os
import sys
import time
import traceback

# Keep the protocol channel clean: anything the library prints goes to stderr.
PROTO = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compat  # noqa: E402  (patches torch before velvet_tts imports it)
from velvet_tts import VelvetVoice  # noqa: E402

_models = {}


def get_model(bundle):
    if bundle not in _models:
        _models.clear()  # keep only one bundle in RAM
        _models[bundle] = VelvetVoice(bundle=bundle, device="cpu", cache_dir=compat.MODELS_DIR)
    return _models[bundle]


def duration(path):
    import soundfile as sf
    info = sf.info(path)
    return round(info.frames / info.samplerate, 2)


def handle(req):
    m = get_model(req.get("bundle", "small"))
    text = req["text"]
    if req.get("normalize"):
        text = m.normalize(text)
    mode = req["mode"]
    if mode == "preset":
        voice = req["voice"]
    elif mode == "clone":
        voice = req["ref_path"]
    elif mode == "design":
        d = req.get("design", {})
        kwargs = {k: d[k] for k in ("emotion", "emotion_strength", "gender", "gender_strength", "speed", "pitch")
                  if d.get(k) not in (None, "")}
        voice = m.generate_voice(description=d["description"], save_path=req["design_voice_path"], **kwargs)
    else:
        raise ValueError(f"unknown mode {mode}")
    t = time.time()
    m.gen(text, voice=voice, output_path=req["out_path"])
    gen_s = time.time() - t
    dur = duration(req["out_path"])
    return {"ok": True, "path": req["out_path"], "seconds": round(gen_s, 2), "duration": dur,
            "normalized_text": text if req.get("normalize") else None}


PROTO.write(json.dumps({"ready": True}) + "\n")
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        reply = handle(json.loads(line))
    except Exception as e:  # report, keep worker alive
        traceback.print_exc()
        reply = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    PROTO.write(json.dumps(reply) + "\n")
