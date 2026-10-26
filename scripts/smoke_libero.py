"""Open one LIBERO task through LeRobot's env wrapper, step it, and save camera images.

uv run python scripts/smoke_libero.py [--suite libero_spatial] [--task-id 0]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vla_lite.libero_utils import ensure_libero_config

ensure_libero_config()

from lerobot.envs.libero import LiberoEnv, _get_suite
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--out", default="outputs/smoke_libero")
    args = ap.parse_args()

    suite = _get_suite(args.suite)
    env = LiberoEnv(task_suite=suite, task_id=args.task_id, task_suite_name=args.suite)
    print(f"suite={args.suite} task_id={args.task_id}")
    print(f"instruction: {env.task_description}")

    t0 = time.perf_counter()
    obs, _ = env.reset(seed=0)
    print(f"reset: {time.perf_counter() - t0:.1f}s (first reset also builds the scene)")

    t0 = time.perf_counter()
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    for _ in range(args.steps):
        obs, *_ = env.step(action)
    dt = (time.perf_counter() - t0) / args.steps
    print(f"sim step (with rendering): {dt * 1000:.1f} ms -> {1 / dt:.0f} Hz")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, img in obs["pixels"].items():
        path = out / f"{args.suite}_{args.task_id}_{name}.png"
        # LIBERO renders upside down; flip for viewing.
        Image.fromarray(np.ascontiguousarray(img[::-1, ::-1])).save(path)
        print(f"saved {path} {img.shape}")
    env.close()


if __name__ == "__main__":
    main()
