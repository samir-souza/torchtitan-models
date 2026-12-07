#!/usr/bin/env bash
# Build the LIBERO simulator environment used by torchtitan_models/models/gr00t_n1_7/eval/libero_client.py.
# Everything is created inside the repo folder: sim/ (Python 3.12 + venv + LIBERO config) and
# assets/ref/LIBERO (LIBERO source). Requires `uv` (pip install uv) and Mesa EGL/OSMesa for headless
# CPU rendering (present on Ubuntu 26.04 images).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
UV="${UV:-$(command -v uv || echo "$REPO/venv/bin/uv")}"
SIM="$REPO/sim"; LIBERO="$REPO/assets/ref/LIBERO"
export UV_PYTHON_INSTALL_DIR="$SIM/python" UV_CACHE_DIR="$SIM/.uv_cache"
"$UV" python install 3.12
"$UV" venv "$SIM/venv" --python 3.12
[ -d "$LIBERO" ] || git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO"
git -C "$LIBERO" checkout -q 8f1084e3132a39270c3a13ebe37270a43ece2a01
"$UV" pip install --python "$SIM/venv/bin/python" -r "$HERE/../eval/requirements-sim.txt"
"$UV" pip install --python "$SIM/venv/bin/python" --no-deps -e "$LIBERO" --config-settings editable_mode=compat
L="$LIBERO/libero/libero"; mkdir -p "$SIM/libero_config"
cat > "$SIM/libero_config/config.yaml" <<YAML
benchmark_root: $L
bddl_files: $L/bddl_files
init_states: $L/init_files
datasets: $L/../datasets
assets: $L/assets
YAML
LIBERO_CONFIG_PATH="$SIM/libero_config" "$SIM/venv/bin/python" -c \
  "from libero.libero import benchmark; print('LIBERO OK:', benchmark.get_benchmark_dict()['libero_10']().get_num_tasks(), 'libero_10 tasks')"
