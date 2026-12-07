"""Orpheus TTS (3B, Q4_K_M GGUF via llama.cpp on CPU) + SNAC 24 kHz decoder.

Line-delimited JSON on stdin/stdout, run inside this engine's .venv.
Supports inline emotion tags such as <laugh>, <chuckle>, <sigh>, <gasp>.
"""
import json, os, platform, sys, time, traceback

PROTO = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

import numpy as np
import soundfile as sf
import torch
import llama_cpp
from llama_cpp import Llama
from snac import SNAC

HERE = os.path.dirname(os.path.abspath(__file__))
GGUF = os.path.join(HERE, "models", "orpheus-3b-0.1-ft-q4_k_m.gguf")

# llama.cpp's Metal backend misbehaves on Intel-Mac GPUs; stay on CPU there.
INTEL_MAC = platform.system() == "Darwin" and platform.machine() == "x86_64"
LLM = Llama(model_path=GGUF, n_ctx=4096, n_threads=os.cpu_count() // 2 or 4,
            n_gpu_layers=0 if INTEL_MAC else -1, verbose=False)
SNAC_MODEL = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval()

START, END_TEXT, START_HUMAN_END, START_AI, START_SPEECH = 128259, 128009, 128260, 128261, 128257
END_SPEECH, AUDIO_BASE = 128258, 128266


def prompt_tokens(voice, text):
    body = LLM.tokenize(f"{voice}: {text}".encode(), add_bos=True, special=True)
    return [START] + body + [END_TEXT, START_HUMAN_END, START_AI, START_SPEECH]


def to_audio(codes):
    """Orpheus emits 7 tokens per frame; redistribute them over SNAC's 3 codebooks."""
    n = len(codes) // 7
    c0, c1, c2 = [], [], []
    for i in range(n):
        f = codes[7 * i: 7 * i + 7]
        c0.append(f[0]); c1 += [f[1], f[4]]; c2 += [f[2], f[3], f[5], f[6]]
    t = [torch.tensor(c, dtype=torch.long).unsqueeze(0) for c in (c0, c1, c2)]
    if any(((x < 0) | (x > 4095)).any() for x in t):
        raise RuntimeError("model produced invalid audio codes, try again or rephrase")
    with torch.inference_mode():
        return SNAC_MODEL.decode(t).squeeze().numpy()


def handle(req):
    t = time.time()
    toks = prompt_tokens(req.get("voice") or "tara", req["text"])
    max_new = int(min(4000, 120 + len(req["text"]) * 14))  # ~86 audio tokens per second of speech
    codes = []
    for tok in LLM.generate(toks, temp=float(req.get("temperature", 0.6)), top_p=float(req.get("top_p", 0.9)),
                            repeat_penalty=float(req.get("repetition_penalty", 1.1)), reset=True):
        if tok == END_SPEECH or tok in (END_TEXT,) or len(codes) >= max_new:
            break
        if tok >= AUDIO_BASE:
            codes.append(tok - AUDIO_BASE - (len(codes) % 7) * 4096)
    if len(codes) < 7:
        raise RuntimeError("no audio generated")
    audio = to_audio(codes)
    sf.write(req["out_path"], audio, 24000)
    return {"ok": True, "path": req["out_path"], "seconds": round(time.time() - t, 2),
            "duration": round(len(audio) / 24000, 2)}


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
