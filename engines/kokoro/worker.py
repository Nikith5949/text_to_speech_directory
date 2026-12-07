"""Kokoro-82M (ONNX) worker — line-delimited JSON on stdin/stdout, run inside this engine's .venv."""
import json, os, sys, time, traceback

PROTO = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

import re
import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

HERE = os.path.dirname(os.path.abspath(__file__))
K = Kokoro(os.path.join(HERE, "models/kokoro-v1.0.onnx"), os.path.join(HERE, "models/voices-v1.0.bin"))
# Voice id prefix letter -> espeak language code
LANG = {"a": "en-us", "b": "en-gb", "e": "es", "f": "fr-fr", "h": "hi", "i": "it", "j": "ja", "p": "pt-br", "z": "cmn"}


def handle(req):
    voice = req["voice"]
    style, blend_with, amt = voice, req.get("blend_voice", "none"), float(req.get("blend", 0))
    if blend_with not in ("", "none", voice) and amt > 0:  # weighted mix of two voice style vectors
        style = K.get_voice_style(voice) * (1 - amt) + K.get_voice_style(blend_with) * amt
    t = time.time()
    lang, speed, gap = LANG.get(voice[0], "en-us"), float(req.get("speed", 1.0)), float(req.get("sentence_pause", 0.25))
    # kokoro-onnx only pauses between ~500-phoneme chunks, so split sentences ourselves to honour the slider
    parts = [p for p in re.split(r"(?<=[.!?…。！？])\s+", req["text"].strip()) if p.strip()]
    chunks, sr = [], 24000
    for i, part in enumerate(parts):
        a, sr = K.create(part, voice=style, speed=speed, lang=lang)
        chunks.append(a)
        if i < len(parts) - 1:
            chunks.append(np.zeros(int(sr * gap), dtype=a.dtype))
    audio = np.concatenate(chunks)
    sf.write(req["out_path"], audio, sr)
    return {"ok": True, "path": req["out_path"], "seconds": round(time.time() - t, 2), "duration": round(len(audio) / sr, 2)}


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
