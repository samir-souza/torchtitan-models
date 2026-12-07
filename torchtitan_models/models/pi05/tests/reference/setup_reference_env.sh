#!/usr/bin/env bash
# Reference environment for the π0.5 parity tests: openpi checkout + a CPU venv with openpi's pins
# (jax 0.5.3 CPU instead of CUDA, flax 0.10.2, orbax 0.11.13, transformers 4.53.2, torch 2.7.1), openpi
# installed without its training-only deps (lerobot, gym, wandb), and openpi's documented PyTorch setup step
# (its transformers_replace files copied into this venv's transformers). Run from the repository root.
set -euo pipefail
ROOT=$(pwd); REF=$ROOT/assets/ref; HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$REF"
[ -d "$REF/openpi" ] || git clone https://github.com/Physical-Intelligence/openpi "$REF/openpi"
UV=${UV:-$(command -v uv || echo "$ROOT/venv/bin/uv")}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$ROOT/sim/python} UV_CACHE_DIR=${UV_CACHE_DIR:-$ROOT/sim/.uv_cache}
V=$REF/venv-openpi
"$UV" venv --python 3.11 "$V"
VIRTUAL_ENV="$V" "$UV" pip install --python "$V/bin/python" --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cpu -r "$HERE/requirements.txt"
VIRTUAL_ENV="$V" "$UV" pip install --python "$V/bin/python" --no-deps -e "$REF/openpi" -e "$REF/openpi/packages/openpi-client"
cp -r "$REF/openpi/src/openpi/models_pytorch/transformers_replace/"* "$V/lib/python3.11/site-packages/transformers/"
# openpi downloads the PaliGemma tokenizer into $OPENPI_DATA_HOME (kept inside the repository)
mkdir -p "$REF/openpi_cache/big_vision"
[ -f "$REF/openpi_cache/big_vision/paligemma_tokenizer.model" ] || \
    curl -sSfo "$REF/openpi_cache/big_vision/paligemma_tokenizer.model" https://storage.googleapis.com/big_vision/paligemma_tokenizer.model
