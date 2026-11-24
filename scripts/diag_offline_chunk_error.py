"""Offline (simulator-free) action-chunk error on the LIBERO training set, by horizon step.

uv run python scripts/diag_offline_chunk_error.py --model lerobot/smolvla_libero
uv run python scripts/diag_offline_chunk_error.py --quant expert:4
uv run python scripts/diag_offline_chunk_error.py --num-steps 3

For sampled training frames the policy predicts a 50-step chunk from the dataset observation;
we compare it with the demonstrated actions at t .. t+49. Two questions:

- Does the checkpoint fit its own training distribution? (overall error; compare checkpoints)
- Is the tail of a chunk less reliable than its head? (error vs. horizon step h) If so,
  executing all 50 actions open-loop is a likely cause of low closed-loop success.

Error is |pred - demo| in units of the per-dimension action std over the dataset (6 motion
dims), plus gripper command agreement. A single demo is one sample of a multimodal action
distribution, so read the trend across h and across checkpoints, not the absolute level.

--quant / --num-steps apply the same changes as the closed-loop experiments
(scripts/run_experiments.py), so the offline error of a compressed model can be set against
its closed-loop success rate.

Writes results/diag/offline_chunk_error__<model>[__<variant>].json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla_lite import libero_dataset as ds
from vla_lite.quantize import fake_quantize_weights, parse_spec
from vla_lite.smolvla_utils import load_smolvla

BINS = [(0, 1), (1, 5), (5, 10), (10, 20), (20, 30), (30, 40), (40, 50)]


def sample_points(suites, episodes_per_task: int, frames_per_episode: int, horizon: int):
    """(suite, task_id, episode_index, frame_index) with a full demo horizon after each frame."""
    points = []
    for suite in suites:
        for task_id in range(10):
            eps = ds.episodes_of_task(suite, task_id)
            for ep in eps[:: max(1, len(eps) // episodes_per_task)][:episodes_per_task]:
                length = len(ds.episode_arrays(ep)[1])
                last = length - horizon
                if last < 0:
                    continue
                ts = np.unique(np.linspace(0, last, frames_per_episode).round().astype(int))
                points += [(suite, task_id, ep, int(t)) for t in ts]
    return points


def to_chw_float(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img).permute(2, 0, 1).float().div(255).unsqueeze(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lerobot/smolvla_libero")
    ap.add_argument("--suites", nargs="+", default=list(ds.SUITES))
    ap.add_argument("--episodes-per-task", type=int, default=2)
    ap.add_argument("--frames-per-episode", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quant", default=None, help="<vision|lm|expert|other|all>:<bits>")
    ap.add_argument("--num-steps", type=int, default=None, help="flow-matching steps")
    args = ap.parse_args()

    policy, pre, post = load_smolvla(args.model)
    cfg = policy.config
    variant, quant_info = "", None
    if args.quant:
        component, bits = parse_spec(args.quant)
        quant_info = fake_quantize_weights(policy, component, bits)
        variant += f"__q_{component}{bits}"
        print(f"quantized: {quant_info}")
    if args.num_steps is not None:
        cfg.num_steps = args.num_steps
        variant += f"__steps{args.num_steps}"
    horizon = cfg.chunk_size
    action_std = np.stack(ds.frames()["action"].to_numpy()).std(0)
    instructions = ds.suite_instructions()
    points = sample_points(args.suites, args.episodes_per_task, args.frames_per_episode, horizon)
    print(f"model={args.model} samples={len(points)} chunk={horizon} flow steps={cfg.num_steps}")

    by_episode: dict[int, list[tuple]] = {}
    for p in points:
        by_episode.setdefault(p[2], []).append(p)

    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    records = []
    t_start = time.perf_counter()
    for n_done, (ep, pts) in enumerate(by_episode.items(), 1):
        states, actions = ds.episode_arrays(ep)
        ts = [p[3] for p in pts]
        imgs = {k: ds.decode_frames(ep, k, ts) for k in ds.IMAGE_KEYS}
        for suite, task_id, _, t in pts:
            obs = {k: to_chw_float(imgs[k][t]) for k in ds.IMAGE_KEYS}
            obs["observation.state"] = torch.from_numpy(states[t]).float().unsqueeze(0)
            obs["task"] = [instructions[suite][task_id]]
            noise = torch.randn(1, horizon, cfg.max_action_dim, generator=gen, device="cuda")
            policy.reset()
            pred = post(policy.predict_action_chunk(pre(obs), noise=noise))[0].float().cpu().numpy()
            demo = actions[t : t + horizon]
            err = np.abs(pred - demo) / action_std  # [horizon, 7]
            records.append(
                {
                    "suite": suite,
                    "task_id": task_id,
                    "episode": ep,
                    "t": t,
                    "motion_err": err[:, :6].mean(1),  # [horizon]
                    "gripper_agree": np.sign(pred[:, 6]) == np.sign(demo[:, 6]),
                }
            )
        if n_done % 10 == 0:
            print(f"  {n_done}/{len(by_episode)} episodes, {time.perf_counter() - t_start:.0f}s")

    def summarize(recs):
        motion = np.stack([r["motion_err"] for r in recs])
        grip = np.stack([r["gripper_agree"] for r in recs])
        return {
            "n": len(recs),
            "motion_err_by_bin": {f"{a}-{b - 1}": float(motion[:, a:b].mean()) for a, b in BINS},
            "gripper_agree_by_bin": {f"{a}-{b - 1}": float(grip[:, a:b].mean()) for a, b in BINS},
            "motion_err_by_h": motion.mean(0).round(4).tolist(),
            "gripper_agree_by_h": grip.mean(0).round(4).tolist(),
        }

    result = {
        "model": args.model,
        "dataset": ds.REPO["repo_id"],
        "num_steps": cfg.num_steps,
        "num_vlm_layers": cfg.num_vlm_layers,
        "quant": quant_info,
        "seed": args.seed,
        "episodes_per_task": args.episodes_per_task,
        "frames_per_episode": args.frames_per_episode,
        "action_std": action_std.tolist(),
        "overall": summarize(records),
        "suites": {s: summarize([r for r in records if r["suite"] == s]) for s in args.suites},
    }

    header = "".join(f"{f'h {a}-{b - 1}':>9s}" for a, b in BINS)
    print(f"\nmotion error (in action std) by horizon step\n{'':16s}{header}")
    for name, s in [*result["suites"].items(), ("overall", result["overall"])]:
        print(f"{name:16s}" + "".join(f"{v:9.3f}" for v in s["motion_err_by_bin"].values()))
    print(f"\ngripper command agreement by horizon step\n{'':16s}{header}")
    for name, s in [*result["suites"].items(), ("overall", result["overall"])]:
        print(f"{name:16s}" + "".join(f"{v:9.3f}" for v in s["gripper_agree_by_bin"].values()))

    out = ROOT / "results" / "diag"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"offline_chunk_error__{args.model.replace('/', '_')}{variant}.json"
    path.write_text(json.dumps(result, indent=2))
    print(f"saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
