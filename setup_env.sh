#!/bin/bash
# Creates the conda environment used for the experiments in the paper:
# Python 3.10, GCC 11.4, CUDA toolkit 11.7.1, PyTorch 2.0.1 (cu117), xFormers 0.0.21 (built from source).
#
# Run from the repository root:
#   bash setup_env.sh
#
# If conda is not installed (for example on Google Colab), Miniforge is installed first.
#
# Optional settings:
#   ENV_NAME               name of the conda environment (default: cdvitemp)
#   CONDA_DIR              where Miniforge is installed when conda is missing (default: ~/miniforge3)
#   TORCH_CUDA_ARCH_LIST   GPU architecture the CUDA extensions are compiled for
#                          (default: the GPU of this machine; 7.0, Tesla V100, if it cannot be detected)
set -e

ENV_NAME="${ENV_NAME:-cdvitemp}"

# conda: use the installed one, otherwise install Miniforge
ACTIVATE="conda activate $ENV_NAME"
if ! command -v conda >/dev/null 2>&1; then
  CONDA_DIR="${CONDA_DIR:-$HOME/miniforge3}"
  if [ ! -x "$CONDA_DIR/bin/conda" ]; then
    echo "=== conda not found: installing Miniforge into $CONDA_DIR ==="
    installer="$(mktemp -d)/miniforge.sh"   # the installer only runs from a file named *.sh
    url="https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
    if command -v wget >/dev/null 2>&1; then
      wget -q -O "$installer" "$url"
    else
      curl -fsSL -o "$installer" "$url"
    fi
    bash "$installer" -b -p "$CONDA_DIR"
    rm -rf "$(dirname "$installer")"
  fi
  export PATH="$CONDA_DIR/bin:$PATH"
  ACTIVATE="source $CONDA_DIR/bin/activate $ENV_NAME"
fi

# GPU architecture of the CUDA extensions: taken from nvidia-smi unless TORCH_CUDA_ARCH_LIST is set
if [ -z "$TORCH_CUDA_ARCH_LIST" ]; then
  caps=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' \r' | grep -E '^[0-9]+\.[0-9]+$' | sort -u || true)
  for cap in $caps; do
    major="${cap%%.*}"
    minor="${cap##*.}"
    if [ "$major" -ge 9 ]; then
      echo "This GPU (architecture $cap) is not supported by PyTorch 2.0.1 with CUDA 11.7."
      exit 1
    fi
    # CUDA 11.7 has no target above 8.6; code compiled for 8.6 runs on the newer 8.x GPUs
    if [ "$major" -eq 8 ] && [ "$minor" -gt 6 ]; then
      cap="8.6"
    fi
    case ";$TORCH_CUDA_ARCH_LIST;" in
      *";$cap;"*) ;;
      *) TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:+$TORCH_CUDA_ARCH_LIST;}$cap" ;;
    esac
  done
  if [ -z "$TORCH_CUDA_ARCH_LIST" ]; then
    echo "The GPU could not be detected with nvidia-smi; compiling for a Tesla V100 (7.0)."
    TORCH_CUDA_ARCH_LIST="7.0"
  fi
fi
export TORCH_CUDA_ARCH_LIST
echo "GPU architecture of the CUDA extensions: $TORCH_CUDA_ARCH_LIST"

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

echo "=== [8/9] Remaining requirements (torch, torchvision and xformers are installed separately; numpy 1.26.4 is used) ==="
REQ_FILE="$(mktemp)"
grep -vE '^(torch|torchvision|xformers) *([=><]|$)' requirements.txt | sed 's/^numpy==.*/numpy==1.26.4/' > "$REQ_FILE"
conda run -n "$ENV_NAME" python -m pip install -r "$REQ_FILE"
rm -f "$REQ_FILE"
conda run -n "$ENV_NAME" python -m pip install gdown psutil scikit-image==0.24.0 numpy==1.26.4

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

echo "Done. Activate the environment with: $ACTIVATE"
