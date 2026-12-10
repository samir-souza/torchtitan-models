"""LIBERO closed-loop evaluation client (runs in the simulator venv: Python 3.12, LIBERO deps).

    LIBERO_CONFIG_PATH=sim/libero_config MUJOCO_GL=egl EGL_PLATFORM=surfaceless PYTHONPATH=<repo> \
        sim/venv/bin/python -m torchtitan_models.models.gr00t_n1_7.eval.libero_client --server localhost:5555 \
        --suite libero_10 --episodes-per-task 20 --workers-per-task 2 --out results.json

Follows Isaac-GR00T's LIBERO evaluation (``gr00t/eval/sim/LIBERO/libero_env.py`` + ``rollout_policy.py``):
both cameras at 256x256 flipped on both axes; state = eef xyz + axis-angle + 2 gripper joints; the
policy's 16-step chunk is executed 8 actions at a time (``n_action_steps=8``) before re-planning;
the gripper action is mapped [0,1] -> [-1,1], binarized and sign-inverted; at most 720 env steps.
Like Isaac-GR00T, episodes start from a seeded ``env.reset()`` (robosuite-randomized placements),
and an episode counts as a success if the task is solved at any step; we stop an episode at its
first success (the success latch makes this equivalent).

``--protocol openpi`` follows openpi's ``examples/libero/main.py`` instead: episodes start from the
suite's fixed initial states (``get_task_init_states``, episode ``i`` uses state ``i``), 10 settle steps
of the no-op action ``[0] * 6 + [-1]``, re-planning every 5 actions, at most 520 steps for libero_10,
and the policy's gripper action is passed to the environment as is (LIBERO convention: -1 open,
+1 close).

Gripper conventions: the policy server announces ``gripper`` in its ping reply. ``unit_open``
(default; GR00T's LIBERO data, 1 = open, 0 = closed) is mapped to the environment by the GR00T
post-processing (binarized) under ``--protocol gr00t``, or linearly (``1 - 2 a``) under openpi;
``env`` (openpi's data) is binarized under gr00t and passed through under openpi.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time

import numpy as np

from torchtitan_models.models.gr00t_n1_7.eval import protocol


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    quat = quat.copy()
    quat[3] = min(max(quat[3], -1.0), 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def process_obs(obs: dict) -> tuple[np.ndarray, np.ndarray]:
    frames = np.stack([obs["agentview_image"][::-1, ::-1], obs["robot0_eye_in_hand_image"][::-1, ::-1]])
    state = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]])
    return np.ascontiguousarray(frames), state.astype(np.float32)


def postprocess_action(a: np.ndarray, gripper: str = "unit_open", protocol: str = "gr00t") -> np.ndarray:
    a = a.astype(np.float64).copy()
    if gripper == "unit_open" and protocol == "gr00t":
        a[..., -1] = np.sign(2.0 * a[..., -1] - 1.0)  # normalize_gripper_action(binarize=True)
        a[..., -1] *= -1.0  # invert_gripper_action
    elif gripper == "unit_open":
        a[..., -1] = 1.0 - 2.0 * a[..., -1]
    elif protocol == "gr00t":
        a[..., -1] = np.sign(a[..., -1])
    elif gripper != "env":
        raise ValueError(f"unknown gripper convention {gripper!r}")
    return a


OPENPI_MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}
OPENPI_SETTLE_STEPS = 10
OPENPI_NOOP = [0.0] * 6 + [-1.0]


def _record(obs: dict) -> tuple[np.ndarray, dict]:
    """One recorded env step: [agent view | wrist view] RGB frame + end-effector / gripper / object positions."""
    frame = np.concatenate([obs["agentview_image"][::-1, ::-1], obs["robot0_eye_in_hand_image"][::-1, ::-1]], axis=1)
    keys = [k for k in obs if k.endswith("_pos") or k in ("robot0_gripper_qpos", "robot0_eef_quat")]
    return np.ascontiguousarray(frame), {k: np.asarray(obs[k], np.float32) for k in keys}


def worker(conn, suite_name: str, task_id: int, record: bool = False) -> None:
    """One env (one task) per process; commands: reset(seed) / step(actions [k, 7]).

    With ``record``, ``step`` also returns every env step's frame and positions (``_record``)."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task = benchmark.get_benchmark_dict()[suite_name]().get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256, ignore_done=True)
    init_states = None  # loaded on first use (openpi protocol only)
    conn.send(("ready", task.language))
    while True:
        cmd, arg = conn.recv()
        if cmd == "reset":
            seed, settle = arg if isinstance(arg, tuple) else (arg, 0)
            env.seed(int(seed))
            obs = env.reset()
            for _ in range(int(settle)):  # diagnostic: open the gripper before the policy starts
                obs, _, _, _ = env.step(OPENPI_NOOP)
            conn.send(process_obs(obs) + (False, 0))
        elif cmd == "reset_init":  # openpi: fixed initial state + settle steps
            seed, idx, settle = arg
            if init_states is None:
                # LIBERO's get_task_init_states calls torch.load with the torch >= 2.6 default
                # weights_only=True, which rejects its own (numpy) init-state files.
                import torch

                path = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
                init_states = torch.load(path, weights_only=False)
            env.seed(int(seed))
            env.reset()
            obs = env.set_init_state(init_states[int(idx) % len(init_states)])
            for _ in range(int(settle)):
                obs, _, _, _ = env.step(OPENPI_NOOP)
            conn.send(process_obs(obs) + (False, 0))
        elif cmd == "step":
            success, n, rec = False, 0, []
            for act in arg:
                obs, _, _, _ = env.step(act)
                n += 1
                if record:
                    rec.append(_record(obs) + (np.asarray(act, np.float32),))
                if env.check_success():
                    success = True
                    break
            conn.send(process_obs(obs) + (success, n) + ((rec,) if record else ()))
        elif cmd == "close":
            env.close()
            conn.close()
            return


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--server", default="localhost:5555")
    p.add_argument("--suite", default="libero_10")
    p.add_argument("--tasks", type=int, nargs="*", default=None, help="task ids (default: all)")
    p.add_argument("--episodes-per-task", type=int, default=20)
    p.add_argument("--workers-per-task", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=None, help="default: 720 (gr00t) / openpi's per-suite limit")
    p.add_argument("--n-action-steps", type=int, default=None, help="default: 8 (gr00t) / 5 (openpi)")
    p.add_argument("--protocol", choices=("gr00t", "openpi"), default="gr00t")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--settle-steps", type=int, default=0,
                   help="gr00t protocol: no-op steps with the gripper open after reset (diagnostic; NVIDIA's eval uses 0)")
    p.add_argument("--video-dir", default="", help="write task<t>_ep<e>_{success,fail}.mp4 + .npz (positions, actions)")
    a = p.parse_args()
    record = bool(a.video_dir)
    if record:
        os.makedirs(a.video_dir, exist_ok=True)
    if a.max_steps is None:
        a.max_steps = 720 if a.protocol == "gr00t" else OPENPI_MAX_STEPS[a.suite]
    if a.n_action_steps is None:
        a.n_action_steps = 8 if a.protocol == "gr00t" else 5

    from libero.libero import benchmark

    n_tasks = benchmark.get_benchmark_dict()[a.suite]().get_num_tasks()
    tasks = a.tasks if a.tasks else list(range(n_tasks))
    sock = protocol.connect(a.server)
    protocol.send(sock, {"cmd": "ping"})
    gripper = protocol.recv(sock)[0].get("gripper", "unit_open")

    ctx = mp.get_context("spawn")
    workers = []  # dicts: conn, task, lang, episodes (seed list), cur
    for t in tasks:
        per = [e for e in range(a.episodes_per_task)]
        for w in range(a.workers_per_task):
            eps = per[w :: a.workers_per_task]
            if not eps:
                continue
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(child, a.suite, t, record), daemon=True)
            proc.start()
            workers.append({"conn": parent, "proc": proc, "task": t, "episodes": eps, "cur": None})
    for w in workers:
        _, w["lang"] = w["conn"].recv()
    print(f"{len(workers)} env workers ready ({len(tasks)} tasks x {a.episodes_per_task} episodes)", flush=True)

    results: list[dict] = []
    t_start = time.time()

    def start_next(w) -> bool:
        if not w["episodes"]:
            w["cur"] = None
            return False
        ep = w["episodes"].pop(0)
        seed = a.seed + 1000 * w["task"] + ep
        if a.protocol == "openpi":
            w["conn"].send(("reset_init", (seed, ep, OPENPI_SETTLE_STEPS)))
        else:
            w["conn"].send(("reset", (seed, a.settle_steps)))
        w["cur"] = {"episode": ep, "seed": seed, "steps": 0}
        w["rec"] = []
        return True

    def save_episode(w, success: bool) -> None:
        import cv2

        name = os.path.join(a.video_dir, f"task{w['task']}_ep{w['cur']['episode']:02d}_{'success' if success else 'fail'}")
        frames = [r[0] for r in w["rec"]]
        if frames:
            h, wd = frames[0].shape[:2]
            vw = cv2.VideoWriter(name + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), 20, (wd, h))
            for f in frames:
                vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
            vw.release()
        keys = w["rec"][0][1].keys() if w["rec"] else []
        np.savez_compressed(name + ".npz", actions=np.stack([r[2] for r in w["rec"]]) if w["rec"] else np.zeros((0, 7)),
                            **{k: np.stack([r[1][k] for r in w["rec"]]) for k in keys})

    for w in workers:
        start_next(w)
    pending = {id(w): w["conn"].recv() for w in workers if w["cur"] is not None}
    n_queries, lat = 0, []
    while pending:
        active = [w for w in workers if id(w) in pending]
        frames = np.stack([pending[id(w)][0] for w in active])
        state = np.stack([pending[id(w)][1] for w in active])
        protocol.send(sock, {"cmd": "act", "langs": [w["lang"] for w in active]}, frames=frames, state=state)
        meta, arrs = protocol.recv(sock)
        lat.append(meta.get("latency_s", 0.0))
        n_queries += 1
        actions = postprocess_action(arrs["actions"][:, : a.n_action_steps], gripper, a.protocol)
        for w, act in zip(active, actions):
            budget = a.max_steps - w["cur"]["steps"]
            w["conn"].send(("step", act[:budget]))
        new_pending = {}
        for w in active:
            frm, st, success, n, *rec = w["conn"].recv()
            if record:
                w["rec"] += rec[0]
            w["cur"]["steps"] += n
            if success or w["cur"]["steps"] >= a.max_steps:
                results.append({"task": w["task"], "language": w["lang"], **w["cur"], "success": bool(success)})
                if record:
                    save_episode(w, bool(success))
                done = sum(1 for r in results)
                rate = sum(r["success"] for r in results) / done
                print(f"[{time.time() - t_start:6.0f}s] task {w['task']} ep {w['cur']['episode']:2d}: "
                      f"{'SUCCESS' if success else 'fail   '} ({w['cur']['steps']} steps) | "
                      f"{done} done, success {rate:.1%}", flush=True)
                if start_next(w):
                    new_pending[id(w)] = w["conn"].recv()
            else:
                new_pending[id(w)] = (frm, st)
        pending = new_pending

    for w in workers:
        w["conn"].send(("close", None))
    per_task = {}
    for r in results:
        d = per_task.setdefault(r["task"], {"language": r["language"], "success": 0, "episodes": 0})
        d["episodes"] += 1
        d["success"] += int(r["success"])
    summary = {
        "suite": a.suite, "episodes": len(results), "successes": sum(r["success"] for r in results),
        "success_rate": sum(r["success"] for r in results) / max(1, len(results)),
        "per_task": {t: {**d, "rate": d["success"] / d["episodes"]} for t, d in sorted(per_task.items())},
        "protocol": {"name": a.protocol, "max_steps": a.max_steps, "n_action_steps": a.n_action_steps, "seed": a.seed,
                     "gripper": gripper},
        "policy_queries": n_queries, "mean_policy_latency_s": float(np.mean(lat)) if lat else None,
        "wall_s": time.time() - t_start, "episodes_detail": results,
    }
    with open(a.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("episodes_detail",)}, indent=2))


if __name__ == "__main__":
    main()
