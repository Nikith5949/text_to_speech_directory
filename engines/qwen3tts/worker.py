"""Qwen3-TTS worker (qwen-tts package): preset speakers + style instruction, voice design, voice cloning.

Line-delimited JSON on stdin/stdout, run inside this engine's .venv. Weights live in models/ (HF cache).
Preset -> *-CustomVoice, design -> 1.7B-VoiceDesign, clone -> *-Base. One model is kept in RAM at a time.
"""
import json, os, sys, time, traceback

PROTO = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HF_HOME", os.path.join(HERE, "models"))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from qwen_tts import Qwen3TTSModel  # noqa: E402

HAS_GPU = torch.cuda.is_available()  # NVIDIA CUDA or AMD ROCm builds both report through torch.cuda
KIND = {"preset": "CustomVoice", "design": "VoiceDesign", "clone": "Base"}
_model = {}


def pick_device(choice):
    """'auto' -> GPU when PyTorch sees one, 'gpu' -> GPU (error if none), 'cpu' -> CPU."""
    choice = (choice or "auto").lower()
    if choice == "cpu":
        return "cpu"
    if choice == "gpu" and not HAS_GPU:
        raise RuntimeError("No GPU visible to PyTorch in this engine (install the GPU build, see README). Pick CPU or Auto.")
    return "cuda:0" if HAS_GPU else "cpu"


def get_model(mode, size, device):
    if mode == "design":
        size = "1.7B"  # VoiceDesign only ships in 1.7B
    name = f"Qwen/Qwen3-TTS-12Hz-{size}-{KIND[mode]}"
    key = (name, device)
    if key not in _model:
        _model.clear()
        if HAS_GPU:
            torch.cuda.empty_cache()
        kw = {"device_map": device, "dtype": torch.float32 if device == "cpu" else torch.bfloat16}
        try:
            import flash_attn  # noqa: F401
            if device != "cpu":
                kw["attn_implementation"] = "flash_attention_2"
        except ImportError:
            pass
        _model[key] = Qwen3TTSModel.from_pretrained(name, **kw)
    return _model[key]


def gen_kwargs(req):
    """Sampling parameters; anything left at 'default' uses the checkpoint's generate_config.json."""
    kw = {"max_new_tokens": int(float(req.get("max_new_tokens", 2048)))}
    for k, cast in (("temperature", float), ("top_p", float), ("top_k", int), ("repetition_penalty", float),
                    ("subtalker_temperature", float), ("subtalker_top_p", float), ("subtalker_top_k", int)):
        v = req.get(k)
        if v not in (None, "", "default"):
            kw[k] = cast(float(v))
    if "temperature" in kw or "top_p" in kw or "top_k" in kw:
        kw["do_sample"] = True
    return kw


def handle(req):
    mode, size = req["mode"], req.get("model_size", "0.6B")
    lang = req.get("language", "Auto")
    seed = str(req.get("seed", "")).strip()
    if seed.lstrip("-").isdigit():
        torch.manual_seed(int(seed))
    device = pick_device(req.get("device"))
    m = get_model(mode, size, device)
    kw = gen_kwargs(req)
    t = time.time()
    if mode == "preset":
        instruct = (req.get("instruct") or "").strip()
        wavs, sr = m.generate_custom_voice(text=req["text"], language=lang, speaker=req["voice"],
                                           **({"instruct": instruct} if instruct else {}), **kw)
    elif mode == "design":
        d = req.get("design", {})
        wavs, sr = m.generate_voice_design(text=req["text"], language=lang, instruct=d["description"], **kw)
        # keep the designed voice as a reusable clone reference (shows up under Clone -> saved voices)
        sf.write(req["design_voice_path"], np.asarray(wavs[0]), sr)
        with open(req["design_voice_path"][:-4] + ".txt", "w", encoding="utf-8") as f:
            f.write(req["text"])
    elif mode == "clone":
        ref = req["ref_path"]
        ref_text = (req.get("ref_text") or "").strip()
        side = ref[:-4] + ".txt"  # transcript saved next to a designed voice
        if not ref_text and os.path.exists(side):
            ref_text = open(side, encoding="utf-8").read().strip()
        xvec = req.get("clone_mode", "auto") == "speaker embedding only" or not ref_text
        prompt = m.create_voice_clone_prompt(ref_audio=ref, ref_text=ref_text or None, x_vector_only_mode=xvec)
        wavs, sr = m.generate_voice_clone(text=req["text"], language=lang, voice_clone_prompt=prompt, **kw)
    else:
        raise ValueError(f"unknown mode {mode}")
    audio = np.asarray(wavs[0], dtype=np.float32)
    sf.write(req["out_path"], audio, sr)
    return {"ok": True, "path": req["out_path"], "seconds": round(time.time() - t, 2),
            "duration": round(len(audio) / sr, 2), "device": device}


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
