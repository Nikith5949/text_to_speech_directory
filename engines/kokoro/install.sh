#!/bin/bash
# Kokoro-82M via kokoro-onnx (no PyTorch needed)
cd "$(dirname "$0")"
uv venv -p 3.12 .venv && VIRTUAL_ENV=.venv uv pip install kokoro-onnx soundfile
mkdir -p models && cd models
for f in kokoro-v1.0.onnx voices-v1.0.bin; do
  [ -f "$f" ] || curl -L -o "$f" "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/$f"
done
