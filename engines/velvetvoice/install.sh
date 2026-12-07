#!/bin/bash
# Reinstall VelvetVoice into its own uv venv (pins in overrides.txt make it run on Intel Macs / torch 2.2.2)
cd "$(dirname "$0")"
uv venv -p 3.12 .venv
VIRTUAL_ENV=.venv uv pip install --override overrides.txt "git+https://github.com/ysharma3501/VelvetVoice.git" \
  "scipy<1.14" "scikit-learn<1.6" "transformers>=4.48,<4.53" "sentence-transformers<5"
VIRTUAL_ENV=.venv uv pip uninstall kernels 2>/dev/null || true
