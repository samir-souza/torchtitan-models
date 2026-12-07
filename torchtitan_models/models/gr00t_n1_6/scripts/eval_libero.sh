#!/usr/bin/env bash
# Closed-loop LIBERO evaluation of GR00T N1.6: the shared harness (gr00t_n1_7/scripts/eval_libero.sh:
# simulator client, SEEDS, SERVER_CORES, ...) with the N1.6 policy server.
#
#   CKPT=outputs/<run>/checkpoint/step-20000 OUT=outputs/eval/<name>.json SEEDS="0 1 2 3 4" \
#       bash torchtitan_models/models/gr00t_n1_6/scripts/eval_libero.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SERVER_MODULE="${SERVER_MODULE:-torchtitan_models.models.gr00t_n1_6.eval.policy_server}"
exec bash "$HERE/../../gr00t_n1_7/scripts/eval_libero.sh" "$@"
