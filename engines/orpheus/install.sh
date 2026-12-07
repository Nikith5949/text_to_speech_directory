#!/bin/bash
# Orpheus 3B (Q4_K_M GGUF, llama.cpp CPU) + SNAC decoder. torch pinned to 2.2.2 (last Intel-Mac wheel).
# Prebuilt CPU wheels for llama-cpp-python come from its own index (no C++ compiler needed on Windows).
cd "$(dirname "$0")"
uv venv -p 3.12 .venv && VIRTUAL_ENV=.venv uv pip install --override overrides.txt \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu --index-strategy unsafe-best-match \
  llama-cpp-python snac soundfile huggingface_hub "numpy<2" || exit 1
PY=.venv/bin/python; [ -x "$PY" ] || PY=.venv/Scripts/python.exe
"$PY" -c "from huggingface_hub import hf_hub_download as d; d('isaiahbjork/orpheus-3b-0.1-ft-Q4_K_M-GGUF','orpheus-3b-0.1-ft-q4_k_m.gguf',local_dir='models')"
