#!/bin/bash
# TinyTTS — pins in overrides.txt give Intel-Mac wheels (torch 2.2.2 needs numpy<2; numba/llvmlite pinned)
cd "$(dirname "$0")"
uv venv -p 3.12 .venv && VIRTUAL_ENV=.venv uv pip install --override overrides.txt tiny-tts soundfile "numpy<2"
