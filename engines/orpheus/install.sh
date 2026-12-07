#!/bin/bash
# Orpheus 3B (Q4_K_M GGUF, llama.cpp CPU) + SNAC decoder. torch pinned to 2.2.2 (last Intel-Mac wheel).
# Prebuilt CPU wheels for llama-cpp-python come from its own index (no C++ compiler needed on Windows).
cd "$(dirname "$0")"
uv venv -p 3.12 .venv && VIRTUAL_ENV=.venv uv pip install --override overrides.txt \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu --index-strategy unsafe-best-match \
  llama-cpp-python snac soundfile huggingface_hub "numpy<2" || exit 1
PY=.venv/bin/python; [ -x "$PY" ] || PY=.venv/Scripts/python.exe
"$PY" -c "from huggingface_hub import hf_hub_download as d; d('isaiahbjork/orpheus-3b-0.1-ft-Q4_K_M-GGUF','orpheus-3b-0.1-ft-q4_k_m.gguf',local_dir='models')" || exit 1

# GPU: on Windows with a Vulkan driver (AMD / NVIDIA / Intel), add the official llama.cpp Vulkan build
# (llama-server, ~40 MB) in llama-vulkan/. The worker uses it for "Run on: gpu / auto". ORPHEUS_GPU=none skips it.
if [ "$OS" = Windows_NT ] && [ "${ORPHEUS_GPU:-auto}" != none ] && [ -f /c/Windows/System32/vulkan-1.dll ]; then
  URL="$("$PY" -c "
import json, urllib.request
rel = json.load(urllib.request.urlopen('https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10'))
print(next(a['browser_download_url'] for r in rel for a in r['assets'] if a['name'].endswith('-bin-win-vulkan-x64.zip')))")"
  if [ -n "$URL" ]; then
    echo "Vulkan driver found: installing llama.cpp GPU build from $URL"
    rm -rf llama-vulkan && mkdir llama-vulkan && curl -sL -o llama-vulkan/llama.zip "$URL" \
      && (cd llama-vulkan && unzip -q llama.zip && rm llama.zip) && llama-vulkan/llama-server.exe --list-devices \
      || { echo "warning: GPU build failed, Orpheus will use the CPU"; rm -rf llama-vulkan; }
  fi
fi
