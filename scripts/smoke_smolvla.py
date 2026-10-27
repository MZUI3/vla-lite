"""Load pretrained SmolVLA, run one action-chunk inference on dummy inputs, report latency/VRAM.

uv run python scripts/smoke_smolvla.py [--model lerobot/smolvla_base] [--iters 20]
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vla_lite.smolvla_utils import dummy_observation, load_smolvla, param_breakdown


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lerobot/smolvla_base")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--task", default="pick up the black bowl and place it on the plate")
    args = ap.parse_args()

    policy, pre, post = load_smolvla(args.model)
    cfg = policy.config
    print(f"model: {args.model}")
    print(f"  inputs: { {k: tuple(v.shape) for k, v in cfg.input_features.items()} }")
    print(
        f"  chunk_size={cfg.chunk_size}, n_action_steps={cfg.n_action_steps}, "
        f"flow steps={cfg.num_steps}, vlm layers={cfg.num_vlm_layers}"
    )
    total = 0.0
    for k, v in param_breakdown(policy).items():
        print(f"  params[{k}] = {v:.1f}M")
        total += v
    print(f"  params[total] = {total:.1f}M")

    batch = pre(dummy_observation(policy, args.task))
    torch.cuda.reset_peak_memory_stats()

    for _ in range(3):  # warmup
        policy.reset()
        policy.predict_action_chunk(batch)
    torch.cuda.synchronize()

    times = []
    for _ in range(args.iters):
        policy.reset()
        t0 = time.perf_counter()
        actions = policy.predict_action_chunk(batch)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)

    actions = post(actions)
    times.sort()
    median = times[len(times) // 2]
    print(f"action chunk: {tuple(actions.shape)}")
    print(f"latency per chunk: median {median:.1f} ms, min {times[0]:.1f} ms")
    print(
        f"  -> {cfg.n_action_steps} actions / chunk = up to {cfg.n_action_steps / median * 1000:.0f} Hz "
        f"if the whole chunk is executed"
    )
    print(f"peak VRAM: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    main()
