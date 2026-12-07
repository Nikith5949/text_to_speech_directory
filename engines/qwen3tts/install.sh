#!/bin/bash
# Qwen3-TTS (Alibaba Qwen) via the qwen-tts package. Weights download into models/ (HF cache) on first use.
cd "$(dirname "$0")"
uv venv -p 3.12 .venv && VIRTUAL_ENV=.venv uv pip install qwen-tts torch torchaudio soundfile huggingface_hub || exit 1
PY=.venv/bin/python; [ -x "$PY" ] || PY=.venv/Scripts/python.exe
# pre-fetch the small preset-voice model so the first run is quick (others download when first used)
HF_HOME="$PWD/models" "$PY" -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice')"
