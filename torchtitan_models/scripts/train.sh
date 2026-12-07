#!/usr/bin/env bash
# Launch a GR00T N1.7 torchtitan fine-tune on Trainium (or any torchtitan device).
#
#   NPROC=8 CONFIG=gr00t_n1_7_libero10 bash torchtitan_models/scripts/train.sh [extra torchtitan args]
#   NPROC=1 MODULE=torchtitan_models.models.gr00t_n1_7.tests.recipes CONFIG=gr00t_n1_7_debugmodel bash torchtitan_models/scripts/train.sh
#
# Env: PYTHON (venv python), NPROC (ranks = logical NeuronCores, default 1), CONFIG,
#      OUTPUT_DIR, RETRIES (relaunch a failed job up to N times, resuming from the latest checkpoint
#      in OUTPUT_DIR/checkpoint; default 0), plus the GR00T_* knobs documented in torchtitan_models/models/gr00t_n1_7/recipes.py.
#      The Neuron runtime occasionally fails an allreduce right after a checkpoint save at 64 ranks
#      ("Invalid NEFF"); use RETRIES with GR00T_SAVE_EVERY > 0 for long runs.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_PARENT="$(cd "$HERE/../.." && pwd)"
PYTHON="${PYTHON:-$PKG_PARENT/venv/bin/python}"
[ -x "$PYTHON" ] || PYTHON=python
NPROC="${NPROC:-1}"
MODULE="${MODULE:-torchtitan_models.models.gr00t_n1_7.recipes}"   # test-only configs: torchtitan_models.models.gr00t_n1_7.tests.recipes
CONFIG="${CONFIG:-gr00t_n1_7_libero10}"
OUTPUT_DIR="${OUTPUT_DIR:-$PKG_PARENT/outputs/$CONFIG}"

export PYTHONPATH="$PKG_PARENT${PYTHONPATH:+:$PYTHONPATH}"

# Persistent Neuron compiler caches (shared by all ranks / runs).
CACHE_ROOT="${GR00T_NEURON_CACHE:-$PKG_PARENT/.neuron_cache}"
export TORCH_NEURONX_NEFF_CACHE_DIR="${TORCH_NEURONX_NEFF_CACHE_DIR:-$CACHE_ROOT/neff}"
export TORCH_NEURONX_HLO_CACHE_DIR="${TORCH_NEURONX_HLO_CACHE_DIR:-$CACHE_ROOT/hlo}"
mkdir -p "$TORCH_NEURONX_NEFF_CACHE_DIR" "$TORCH_NEURONX_HLO_CACHE_DIR" "$OUTPUT_DIR"
# One intra-op thread per rank: 64 ranks share 96 physical cores (see PROFILING.md, O2).
# Trackio run store (components/metrics.py), inside the repo: `trackio show --project gr00t-n1.7`.
export TRACKIO_DIR="${TRACKIO_DIR:-$PKG_PARENT/outputs/trackio}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false

CMD=("$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NPROC"
     -m torchtitan_models.train --module "$MODULE" --config "$CONFIG" --output-dir "$OUTPUT_DIR" "$@")
RETRIES="${RETRIES:-0}"
[ "$RETRIES" -eq 0 ] && exec "${CMD[@]}"
for attempt in $(seq 0 "$RETRIES"); do
  echo "[train.sh] $(date -u +%FT%TZ) attempt $attempt" | tee -a "$OUTPUT_DIR/attempts.log"
  rc=0; "${CMD[@]}" || rc=$?
  echo "[train.sh] $(date -u +%FT%TZ) attempt $attempt exit $rc" | tee -a "$OUTPUT_DIR/attempts.log"
  [ "$rc" -eq 0 ] && exit 0
  [ "$attempt" -lt "$RETRIES" ] && sleep 60  # let the runtime release the cores, then resume
done
exit "$rc"
