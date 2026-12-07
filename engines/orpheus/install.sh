#!/bin/bash
# Orpheus 3B (Q4_K_M GGUF, llama.cpp CPU) + SNAC decoder. torch pinned to 2.2.2 (last Intel-Mac wheel).
cd "$(dirname "$0")"
uv venv -p 3.12 .venv && VIRTUAL_ENV=.venv uv pip install --override overrides.txt llama-cpp-python snac soundfile huggingface_hub "numpy<2"
.venv/bin/python -c "from huggingface_hub import hf_hub_download as d; d('isaiahbjork/orpheus-3b-0.1-ft-Q4_K_M-GGUF','orpheus-3b-0.1-ft-q4_k_m.gguf',local_dir='models')"
