#!/usr/bin/env bash
# CPU reference environment for the Qwen3.5 parity tests: Hugging Face transformers 5.2.0 (the first release with
# qwen3_5_moe; the checkpoint was written with a 4.57 dev build), pure-PyTorch GDN fallback (no fla / causal-conv1d).
#
#   bash torchtitan_models/models/qwen3_5/tests/reference/setup_reference_env.sh   # -> assets/ref/venv-qwen35
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
VENV="${VENV:-$ROOT/assets/ref/venv-qwen35}"
UV="${UV:-$(command -v uv || echo "$ROOT/venv/bin/uv")}"
"$UV" venv --python 3.12 "$VENV"
"$UV" pip install --python "$VENV/bin/python" --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchvision==0.24.1
"$UV" pip install --python "$VENV/bin/python" transformers==5.2.0 safetensors accelerate pillow numpy
"$VENV/bin/python" -c "import transformers, torch; from transformers import Qwen3_5MoeForConditionalGeneration; print('ok', transformers.__version__, torch.__version__)"
