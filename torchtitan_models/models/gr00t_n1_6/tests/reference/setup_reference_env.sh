#!/usr/bin/env bash
# Reference environment for the GR00T N1.6 parity tests: Isaac-GR00T n1d6 checkout + a CPU venv
# pinned to its dependencies (transformers 4.51.3, torch 2.7.1, albumentations 1.4.18, pillow
# 12.1.1 from its uv.lock). GPU-only packages (flash-attn, deepspeed, tensorrt) are left out.
# Run from the repository root. Creates assets/ref/Isaac-GR00T-n1d6 and assets/ref/venv-gr00t-n1d6.
set -euo pipefail
ROOT=$(pwd)
REF=$ROOT/assets/ref
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$REF"
if [ ! -d "$REF/Isaac-GR00T-n1d6" ]; then
    git clone --depth 1 --branch n1d6 https://github.com/NVIDIA/Isaac-GR00T "$REF/Isaac-GR00T-n1d6"
fi
UV=${UV:-$(command -v uv || echo "$ROOT/venv/bin/uv")}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$ROOT/sim/python} UV_CACHE_DIR=${UV_CACHE_DIR:-$ROOT/sim/.uv_cache}
"$UV" venv --python 3.12 "$REF/venv-gr00t-n1d6"
VIRTUAL_ENV="$REF/venv-gr00t-n1d6" "$UV" pip install --python "$REF/venv-gr00t-n1d6/bin/python" \
    --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu -r "$HERE/requirements.txt"
