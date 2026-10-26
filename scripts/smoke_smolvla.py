"""Load pretrained SmolVLA, run one action-chunk inference on dummy inputs, report latency/VRAM.

uv run python scripts/smoke_smolvla.py [--model lerobot/smolvla_base] [--iters 20]
"""

import argparse
import time
from collections import defaultdict

import torch
from lerobot.configs.types import FeatureType
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors


def param_breakdown(policy: torch.nn.Module) -> dict[str, float]:
    """Parameter count (M) per SmolVLA component."""
    groups: dict[str, int] = defaultdict(int)
    for name, p in policy.named_parameters():
        if "vision_model" in name:
            key = "vision encoder"
        elif "lm_expert" in name:
            key = "action expert"
        elif "text_model" in name:
            key = "language model"
        else:
            key = "projections / other"
        groups[key] += p.numel()
    return {k: v / 1e6 for k, v in groups.items()}


def dummy_batch(policy: SmolVLAPolicy, task: str) -> dict:
    batch = {"task": [task]}
    for key, feat in policy.config.input_features.items():
        if feat.type == FeatureType.VISUAL:
            batch[key] = torch.rand(1, *feat.shape)  # float image in [0, 1], (B, C, H, W)
        elif feat.type == FeatureType.STATE:
            batch[key] = torch.zeros(1, *feat.shape)
    return batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lerobot/smolvla_base")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--task", default="pick up the black bowl and place it on the plate")
    args = ap.parse_args()

    device = "cuda"
    policy = SmolVLAPolicy.from_pretrained(args.model).to(device).eval()
    try:
        pre, post = make_pre_post_processors(policy.config, pretrained_path=args.model)
    except Exception as e:  # noqa: BLE001 - checkpoints without saved processors
        print(f"[warn] no saved processors in {args.model} ({e}); using fresh ones without stats")
        pre, post = make_smolvla_pre_post_processors(policy.config, dataset_stats=None)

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

    batch = pre(dummy_batch(policy, args.task))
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
