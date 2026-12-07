#!/usr/bin/env bash
# Closed-loop LIBERO evaluation: policy server (training venv, Trainium or CPU) + simulator client (sim venv).
#
#   CKPT=outputs/<run>/checkpoint/step-18000 OUT=outputs/eval/<name>.json bash torchtitan_models/models/gr00t_n1_7/scripts/eval_libero.sh
#   SEEDS="0 1 2" CKPT=... OUT=outputs/eval/<name>.json bash torchtitan_models/models/gr00t_n1_7/scripts/eval_libero.sh   # multi-seed
#
# SEEDS runs one evaluation per seed in parallel (server on NeuronCore SERVER_CORES+i, port PORT+i,
# output <name>_seed<s>.json) and writes the aggregate to <name>.json (scripts/eval_summary.py).
# Success varies by several points between seeds of the same checkpoint: use >= 3 seeds to compare.
#
# Env: CKPT (GR00T HF checkpoint dir), OUT, STATS (normalization statistics), DEVICE (neuron|cpu), BATCH,
#      EPISODES (per task, default 20), WORKERS_PER_TASK (default 4), SUITE (libero_10), PORT, SEED,
#      SERVER_CORES (NeuronCores for the policy server, default 0; unpinned it claims every device),
#      SERVER_MODULE (policy server module, default the GR00T N1.7 one; other models pass theirs), SERVER_ARGS,
#      PROTOCOL (gr00t | openpi: client episode protocol, see eval/libero_client.py; default gr00t).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(cd "$HERE/../../../.." && pwd)"
: "${CKPT:?set CKPT}"; : "${OUT:?set OUT}"
STATS="${STATS:-$REPO/assets/data/libero_10_no_noops_1.0.0_lerobot/meta/gr00t_statistics.json}"
DEVICE="${DEVICE:-neuron}"; EPISODES="${EPISODES:-20}"; WPT="${WORKERS_PER_TASK:-4}"; SUITE="${SUITE:-libero_10}"
PORT="${PORT:-5555}"; SEED="${SEED:-0}"; BATCH="${BATCH:-$((10 * WPT))}"
SERVER_MODULE="${SERVER_MODULE:-torchtitan_models.models.gr00t_n1_7.eval.policy_server}"
mkdir -p "$(dirname "$OUT")"
if [ -n "${SEEDS:-}" ]; then
  i=0; pids=(); outs=()
  for s in $SEEDS; do
    o="${OUT%.json}_seed$s.json"; outs+=("$o")
    SEEDS= SEED=$s OUT="$o" PORT=$((PORT + i)) SERVER_CORES=$(( ${SERVER_CORES:-0} + i )) \
      bash "${BASH_SOURCE[0]}" > "${o%.json}.client.log" 2>&1 &
    pids+=($!); i=$((i + 1))
  done
  rc=0; for p in "${pids[@]}"; do wait "$p" || rc=$?; done
  PYTHONPATH="$REPO" "$REPO/venv/bin/python" -m torchtitan_models.models.gr00t_n1_7.scripts.eval_summary "${outs[@]}" --out "$OUT"
  exit $rc
fi
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
[ "$DEVICE" = cpu ] && export TORCH_DEVICE_BACKEND_AUTOLOAD=0
NEURON_RT_VISIBLE_CORES="${SERVER_CORES:-0}" "$REPO/venv/bin/python" -m "$SERVER_MODULE" --ckpt "$CKPT" --stats "$STATS" --device "$DEVICE" \
  --batch "$BATCH" --port "$PORT" --seed "$SEED" ${SERVER_ARGS:-} > "${OUT%.json}.server.log" 2>&1 &
SERVER=$!; trap 'kill $SERVER 2>/dev/null || true' EXIT
until grep -q "listening" "${OUT%.json}.server.log"; do kill -0 $SERVER || { cat "${OUT%.json}.server.log"; exit 1; }; sleep 5; done
LIBERO_CONFIG_PATH="$REPO/sim/libero_config" MUJOCO_GL=egl EGL_PLATFORM=surfaceless LP_NUM_THREADS="${LP_NUM_THREADS:-2}" \
  "$REPO/sim/venv/bin/python" -m torchtitan_models.models.gr00t_n1_7.eval.libero_client --server "localhost:$PORT" --suite "$SUITE" \
  --episodes-per-task "$EPISODES" --workers-per-task "$WPT" --seed "$SEED" --protocol "${PROTOCOL:-gr00t}" --out "$OUT"
