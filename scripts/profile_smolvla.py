"""Stage-level latency breakdown of SmolVLA inference (prefix pass vs. flow-matching denoise steps).

uv run python scripts/profile_smolvla.py [--model lerobot/smolvla_libero] [--iters 20]

Writes results/profile/<model>__<gpu>.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vla_lite.profiling import smolvla_stage_timer, summarize
from vla_lite.smolvla_utils import dummy_observation, load_smolvla, param_breakdown


def end_to_end_ms(policy, batch, iters: int) -> list[float]:
    times = []
    for _ in range(iters):
        policy.reset()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        policy.predict_action_chunk(batch)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return sorted(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lerobot/smolvla_libero")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--task", default="pick up the black bowl and place it on the plate")
    ap.add_argument(
        "--num-steps", type=int, default=None, help="flow-matching denoise steps (default: config)"
    )
    args = ap.parse_args()

    policy, pre, _ = load_smolvla(args.model)
    cfg = policy.config
    if args.num_steps is not None:
        cfg.num_steps = args.num_steps
    batch = pre(dummy_observation(policy, args.task))

    for _ in range(3):  # warmup
        policy.reset()
        policy.predict_action_chunk(batch)

    torch.cuda.reset_peak_memory_stats()
    e2e = end_to_end_ms(policy, batch, args.iters)
    peak_gb = torch.cuda.max_memory_allocated() / 2**30

    with smolvla_stage_timer(policy) as timer:
        for _ in range(args.iters):
            policy.reset()
            policy.predict_action_chunk(batch)
    stages = summarize(timer.times, args.iters, cfg.num_steps)

    n_cams = sum(1 for k in cfg.input_features if k.startswith("observation.images"))
    dtypes = sorted({str(p.dtype) for p in policy.parameters()})
    median = e2e[len(e2e) // 2]

    print(f"model: {args.model} | GPU: {torch.cuda.get_device_name(0)} | params dtype: {dtypes}")
    print(f"cameras={n_cams}, flow steps={cfg.num_steps}, chunk={cfg.chunk_size}")
    print(
        f"end-to-end per chunk: median {median:.1f} ms (min {e2e[0]:.1f}), peak VRAM {peak_gb:.2f} GB"
    )
    print(f"{'stage':32s} {'calls':>6s} {'ms/chunk':>10s}")
    for stage, row in stages.items():
        print(f"{stage:32s} {row['calls_per_chunk']:6.0f} {row['ms_per_chunk']:10.1f}")

    out = ROOT / "results" / "profile"
    out.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(0).replace("NVIDIA GeForce ", "").replace(" ", "")
    steps_tag = f"__steps{args.num_steps}" if args.num_steps is not None else ""
    path = out / f"{args.model.replace('/', '_')}__{gpu}{steps_tag}.json"
    path.write_text(
        json.dumps(
            {
                "model": args.model,
                "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "param_dtypes": dtypes,
                "params_m": param_breakdown(policy),
                "cameras": n_cams,
                "num_steps": cfg.num_steps,
                "chunk_size": cfg.chunk_size,
                "end_to_end_ms": {"median": median, "min": e2e[0], "all": e2e},
                "peak_vram_gb": peak_gb,
                "stages": stages,
            },
            indent=2,
        )
    )
    print(f"saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
