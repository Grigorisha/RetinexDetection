#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="Retinexformer"
PYTHON_VERSION="${PYTHON_VERSION:-3.9}"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage:
  bash setup_env.sh

What it does:
  - Creates conda env "retinexformer" (python 3.9 by default)
  - Installs PyTorch (GPU if nvidia-smi is available, otherwise CPU)
  - Installs required pip packages
  - Runs: python setup.py develop --no_cuda_ext

Optional env vars:
  PYTHON_VERSION=3.9   (default: 3.9)
EOF
  exit 0
fi

if [[ ! -f "setup.py" ]]; then
  echo "ERROR: Run this script from the Retinexformer repo root (setup.py not found)." >&2
  exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda not found. Install Miniconda/Anaconda first, then re-run." >&2
  exit 1
fi

# Enable 'conda activate' in non-interactive shell.
source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "Conda env '${ENV_NAME}' already exists. Skipping creation."
else
  conda create -n "${ENV_NAME}" "python=${PYTHON_VERSION}" -y
fi

conda activate "${ENV_NAME}"

HAS_GPU="0"
if command -v nvidia-smi >/dev/null 2>&1; then
  if nvidia-smi -L >/dev/null 2>&1; then
    HAS_GPU="1"
  fi
fi

if [[ "${HAS_GPU}" == "1" ]]; then
  echo "Detected NVIDIA GPU. Installing CUDA-enabled PyTorch (CUDA 11.8)."
  conda install -y pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
else
  echo "No NVIDIA GPU detected (or nvidia-smi not available). Installing CPU-only PyTorch."
  conda install -y pytorch torchvision torchaudio cpuonly -c pytorch
fi

python -m pip install --upgrade pip

python -m pip install \
  matplotlib scikit-learn scikit-image opencv-python yacs joblib natsort h5py tqdm tensorboard \
  einops gdown addict future lmdb numpy pyyaml requests scipy yapf lpips thop timm

python setup.py develop --no_cuda_ext

python - <<'PY'
import sys
import torch
print("Python:", sys.version.split()[0])
print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
PY

echo "Done. To use:"
echo "  source \"$(conda info --base)/etc/profile.d/conda.sh\" && conda activate ${ENV_NAME}"
