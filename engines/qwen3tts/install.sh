#!/bin/bash
# Qwen3-TTS (Alibaba Qwen) via the qwen-tts package. Weights download into models/ (HF cache) on first use.
# GPU: on Windows with a supported AMD Radeon (RX 7000 / RX 9000 / AI PRO) the ROCm build of PyTorch is added;
# with an NVIDIA card the CUDA build. A fast CPU-only PyTorch is then kept in .torch-cpu for "Run on: cpu"
# (the ROCm build is many times slower on CPU). Set QWEN_GPU=none to skip the GPU build.
cd "$(dirname "$0")"
uv venv -p 3.12 .venv && VIRTUAL_ENV=.venv uv pip install qwen-tts torch torchaudio soundfile huggingface_hub || exit 1
PY=.venv/bin/python; [ -x "$PY" ] || PY=.venv/Scripts/python.exe

GPU="${QWEN_GPU:-auto}"
if [ "$GPU" = auto ]; then
  GPU=none
  if command -v nvidia-smi >/dev/null 2>&1; then GPU=cuda
  elif [ "$OS" = Windows_NT ] && powershell.exe -NoProfile -Command "(Get-CimInstance Win32_VideoController).Name" 2>/dev/null \
       | grep -qiE "Radeon (RX (7[0-9]{3}|9[0-9]{3})|AI PRO)"; then GPU=rocm
  fi
fi
CPU_TORCH="$("$PY" -c "import torch,torchaudio;print('torch=='+torch.__version__.split('+')[0], 'torchaudio=='+torchaudio.__version__.split('+')[0])")"
case "$GPU" in
  rocm)
    echo "AMD Radeon found: installing PyTorch for ROCm (Windows, AMD driver 26.2.2 or newer needed)"
    B=https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1
    VIRTUAL_ENV=.venv uv pip install "$B/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl" "$B/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl" \
      "$B/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl" "$B/rocm-7.2.1.tar.gz" \
      "$B/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl" "$B/torchaudio-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl" || GPU=none ;;
  cuda)
    echo "NVIDIA GPU found: installing PyTorch for CUDA"
    VIRTUAL_ENV=.venv uv pip install --reinstall-package torch --reinstall-package torchaudio \
      --index-url https://download.pytorch.org/whl/cu128 torch torchaudio || GPU=none ;;
esac
if [ "$GPU" != none ]; then
  "$PY" -c "import torch; assert torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0))" || echo "warning: GPU build installed but no GPU visible"
  # fast CPU PyTorch on the side for "Run on: cpu" (the server puts it first on PYTHONPATH)
  VIRTUAL_ENV=.venv uv pip install --target .torch-cpu --no-deps --index-url https://download.pytorch.org/whl/cpu $CPU_TORCH
fi

# pre-fetch the small preset-voice model so the first run is quick (others download when first used)
HF_HOME="$PWD/models" "$PY" -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice')"
