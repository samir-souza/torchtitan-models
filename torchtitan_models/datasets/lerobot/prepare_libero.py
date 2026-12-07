"""Download a LIBERO LeRobot dataset, decode a sample of episodes and compute statistics.

    python -m torchtitan_models.datasets.lerobot.prepare_libero \
        --repo-id IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot \
        --root assets/data/libero_10_no_noops_1.0.0_lerobot \
        --num-episodes 40 --workers 32

Writes
  <root>/meta/modality.json            GR00T modality layout (libero_sim)
  <root>/meta/gr00t_statistics.json    q01/q99/min/max/mean/std over *all* episodes
  <root>/.frame_cache/<view>/episode_XXXXXX.npy   decoded uint8 frames (sampled episodes)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

from torchtitan_models.datasets.lerobot.embodiment import libero_embodiment, write_modality_json
from torchtitan_models.datasets.lerobot.dataset import LeRobotDataset


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-id", default="IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot")
    p.add_argument("--root", required=True)
    p.add_argument("--num-episodes", type=int, default=40, help="episodes to decode (-1 = all)")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--skip-download", action="store_true")
    a = p.parse_args()

    if not a.skip_download and not os.path.exists(os.path.join(a.root, "meta", "info.json")):
        from huggingface_hub import snapshot_download

        snapshot_download(a.repo_id, repo_type="dataset", local_dir=a.root, max_workers=16)

    emb = libero_embodiment()
    write_modality_json(emb, os.path.join(a.root, "meta", "modality.json"))

    full = LeRobotDataset(a.root, emb)  # all episodes (low-dim only, cheap)
    stats = full.compute_statistics()
    with open(os.path.join(a.root, "meta", "gr00t_statistics.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"statistics over {len(full.episodes)} episodes / {sum(e.length for e in full.episodes)} frames")

    n = len(full.episode_ids) if a.num_episodes < 0 else min(a.num_episodes, len(full.episode_ids))
    jobs = [(vk, ep) for ep in full.episode_ids[:n] for vk in emb.video_keys.values()]
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for i, _ in enumerate(ex.map(lambda j: full.ensure_decoded(*j), jobs)):
            if (i + 1) % 20 == 0 or i + 1 == len(jobs):
                print(f"decoded {i + 1}/{len(jobs)} videos ({time.time() - t0:.0f}s)", flush=True)
    sample = LeRobotDataset(a.root, emb, max_episodes=n)
    print(f"sample: {n} episodes, {sample.num_steps} training steps (horizon {emb.action_horizon})")


if __name__ == "__main__":
    main()
