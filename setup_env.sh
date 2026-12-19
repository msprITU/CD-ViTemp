#!/bin/bash
# Creates the conda environment used for the experiments in the paper:
# Python 3.10, GCC 11.4, CUDA toolkit 11.7.1, PyTorch 2.0.1 (cu117), xFormers 0.0.21 (built from source).
#
# Run from the repository root:
#   bash setup_env.sh
#
# Optional settings:
#   ENV_NAME               name of the conda environment (default: cdvitemp)
#   TORCH_CUDA_ARCH_LIST   GPU architecture the CUDA extensions are compiled for
#                          (default: 7.0, Tesla V100; use 8.6 for RTX 30xx / RTX A6000)
set -e

ENV_NAME="${ENV_NAME:-cdvitemp}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-7.0}"

echo "=== [1/9] Conda environment ==="
conda create -n "$ENV_NAME" python=3.10 -y

echo "=== [2/9] Build tools ==="
conda run -n "$ENV_NAME" conda install -y -c conda-forge cmake ninja git pkg-config

echo "=== [3/9] GCC/G++ (compatible with CUDA 11.x) ==="
conda run -n "$ENV_NAME" conda remove -y gcc_linux-64 gxx_linux-64 || true
conda run -n "$ENV_NAME" conda install -y -c conda-forge gcc_linux-64=11.4.0 gxx_linux-64=11.4.0

echo "=== [4/9] CUDA 11.7.1 toolkit ==="
conda run -n "$ENV_NAME" conda install -y -c "nvidia/label/cuda-11.7.1" cuda-toolkit=11.7.1

echo "=== [5/9] PyTorch 2.0.1 + cu117 ==="
conda run -n "$ENV_NAME" python -m pip install --upgrade pip
conda run -n "$ENV_NAME" python -m pip install --index-url https://download.pytorch.org/whl/cu117 \
  torch==2.0.1 torchvision==0.15.2

echo "=== [6/9] OpenCV ==="
conda run -n "$ENV_NAME" python -m pip install opencv-python-headless==4.7.0.72

echo "=== [7/9] Packaging tools + Cython (setuptools<81 keeps pkg_resources) ==="
conda run -n "$ENV_NAME" python -m pip install -U pip "setuptools<81" wheel cython

echo "=== [8/9] Remaining requirements (torch, torchvision and xformers are installed separately) ==="
REQ_FILE="$(mktemp)"
grep -vE '^(torch|torchvision|xformers) *([=><]|$)' requirements.txt > "$REQ_FILE"
conda run -n "$ENV_NAME" python -m pip install -r "$REQ_FILE"
rm -f "$REQ_FILE"
conda run -n "$ENV_NAME" python -m pip install gdown

echo "=== [8.5/9] xFormers 0.0.21 (built from source) ==="
conda run -n "$ENV_NAME" bash -lc '
  set -e
  export CUDA_HOME="$CONDA_PREFIX"
  export PATH="$CUDA_HOME/bin:$PATH"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
  export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-7.0}"
  export FORCE_CUDA=1
  export MAX_JOBS=$(nproc)
  export CMAKE_BUILD_PARALLEL_LEVEL=$(nproc)
  python -m pip install -U pip "setuptools<81" wheel
  python -m pip install ninja pybind11 packaging
  python -m pip install --no-build-isolation --use-pep517 -v xformers==0.0.21
'

echo "=== [9/9] Build and install this repository (Detectron2 extensions) ==="
conda run -n "$ENV_NAME" bash -lc '
  set -e
  export CUDA_HOME="$CONDA_PREFIX"
  export PATH="$CUDA_HOME/bin:$PATH"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
  export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-7.0}"
  export FORCE_CUDA=1
  export MAX_JOBS=$(nproc)
  export CMAKE_BUILD_PARALLEL_LEVEL=$(nproc)
  python -m pip install "setuptools<81"
  python -m pip install --no-build-isolation --use-pep517 -e .
'

echo "Done. Activate the environment with: conda activate $ENV_NAME"
