"""Training entry point (thin wrapper around ``torchtitan.train``).

    torchrun --nproc_per_node=N -m torchtitan_models.train \
        --module torchtitan_models.models.gr00t_n1_7.recipes --config gr00t_n1_7_libero10 --output-dir outputs/run

Identical CLI to ``python -m torchtitan.train``; it only makes torchtitan 0.4.0
importable on torch 2.14 first (see ``torchtitan_models/models/gr00t_n1_7/_compat.py``).
"""

from torchtitan_models._compat import ensure_torchtitan_importable

ensure_torchtitan_importable()

from torchtitan.train import main  # noqa: E402

if __name__ == "__main__":
    main()
