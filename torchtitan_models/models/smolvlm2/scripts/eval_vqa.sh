#!/usr/bin/env bash
# Held-out Cauldron evaluation of a SmolVLM2 checkpoint on CPU, sharded over processes, then merged.
#
#   OUT=outputs/smolvlm2_eval/base.json bash torchtitan_models/models/smolvlm2/scripts/eval_vqa.sh
#   WEIGHTS=outputs/smolvlm2_cauldron/checkpoint/step-600 OUT=outputs/smolvlm2_eval/ft.json bash .../eval_vqa.sh
#
# Env: WEIGHTS (default: the release), OUT, SHARDS [12], THREADS per shard [8], extra args -> eval/vqa.py
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../../.." && pwd)"
PYTHON="${PYTHON:-$ROOT/venv/bin/python}"
SHARDS="${SHARDS:-12}"; THREADS="${THREADS:-8}"; OUT="${OUT:?set OUT=<result.json>}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" TORCH_DEVICE_BACKEND_AUTOLOAD=0 TOKENIZERS_PARALLELISM=false
mkdir -p "$(dirname "$OUT")"
parts=()
for k in $(seq 0 $((SHARDS - 1))); do
  part="${OUT%.json}.shard$k.json"; parts+=("$part")
  OMP_NUM_THREADS=$THREADS "$PYTHON" -m torchtitan_models.models.smolvlm2.eval.vqa ${WEIGHTS:+--weights "$WEIGHTS"} \
      --shard "$k/$SHARDS" --out "$part" "$@" > "${part%.json}.log" 2>&1 &
done
wait
"$PYTHON" -m torchtitan_models.models.smolvlm2.eval.vqa --merge "${parts[@]}" --out "$OUT"
