#!/usr/bin/env bash
# Closed-loop LIBERO evaluation of π0.5 through the shared harness (gr00t_n1_7/scripts/eval_libero.sh).
#
#   # our fine-tune (GR00T LIBERO-10 data, our norm stats), openpi's protocol:
#   CKPT=outputs/<run>/checkpoint/step-30000 OUT=outputs/eval/pi05_ours.json SEEDS="0 1 2 3 4" \
#       bash torchtitan_models/models/pi05/scripts/eval_libero.sh
#   # openpi's released pi05_libero (its own norm stats and gripper convention):
#   CKPT=assets/hf/pi05_libero STATS=assets/hf/pi05_libero_openpi_assets/assets/physical-intelligence/libero/norm_stats.json \
#       GRIPPER=env OUT=outputs/eval/pi05_openpi.json bash torchtitan_models/models/pi05/scripts/eval_libero.sh
#
# Env (in addition to the shared ones): STATS (openpi-format norm_stats.json; default the LIBERO-10 stats
# of our data), GRIPPER (unit_open | env: the training data's gripper convention; default unit_open),
# PROTOCOL (default openpi), EPISODES (default 50 = openpi's trials per task).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(cd "$HERE/../../../.." && pwd)"
export STATS="${STATS:-$REPO/assets/data/libero_10_no_noops_1.0.0_lerobot/meta/pi05_norm_stats.json}"
export SERVER_MODULE="${SERVER_MODULE:-torchtitan_models.models.pi05.eval.policy_server}"
export SERVER_ARGS="--gripper ${GRIPPER:-unit_open} ${SERVER_ARGS:-}"
export PROTOCOL="${PROTOCOL:-openpi}" EPISODES="${EPISODES:-50}"
exec bash "$HERE/../../gr00t_n1_7/scripts/eval_libero.sh" "$@"
