"""Shims so VelvetVoice (built for torch>=2.5) runs on torch 2.2.2, the last Intel-Mac wheel."""
import os, torch

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
_orig_load = torch.load

def _load(f, *a, **k):
    if isinstance(f, os.PathLike):
        f = os.fspath(f)
    # torch 2.2's weights_only unpickler lacks the allowlist newer torch has;
    # relax it only for model files downloaded from the VelvetVoice HF repo into ./models.
    if isinstance(f, str) and os.path.realpath(f).startswith(os.path.realpath(MODELS_DIR)):
        k["weights_only"] = False
    return _orig_load(f, *a, **k)

torch.load = _load

# torch.compile (Dynamo) isn't available on Python 3.12 with torch 2.2; it's only an
# optimisation, so turn it into a pass-through.
def _no_compile(model=None, *a, **k):
    return model if model is not None else (lambda f: f)
torch.compile = _no_compile

# llama.cpp's Metal backend gives garbage on Intel-Mac GPUs (no simdgroup matmul),
# which breaks the text normalizer. Force it onto the CPU.
import platform
if platform.system() == "Darwin" and platform.machine() == "x86_64":
    import llama_cpp
    llama_cpp.llama_supports_gpu_offload = lambda: False
