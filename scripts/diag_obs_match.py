"""Does the policy see the same kind of observation at eval time as in its training data?

uv run python scripts/diag_obs_match.py [--suite libero_spatial] [--task-id 0]

Compares, for one LIBERO task:
- state: env reset state (after LeRobot's LIBERO processor) vs. first-frame states of the
  training episodes (lerobot/libero) for the same instruction, in units of dataset std;
- images: the image the policy receives vs. a training frame, saved side by side.

Writes results/diag/obs_match_<suite>_<task>.{json,png}.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla_lite.eval_libero import (
    LiberoEnvConfig,
    make_env,
    make_env_pre_post_processors,
    preprocess_observation,
)

DATASET = {"repo_id": "lerobot/libero", "repo_type": "dataset"}


def dataset_task_frames(instruction: str):
    """First-frame states of every training episode with this instruction + one video ref."""
    import pandas as pd
    from huggingface_hub import hf_hub_download, snapshot_download

    tasks = pd.read_parquet(hf_hub_download(filename="meta/tasks.parquet", **DATASET))
    task_index = int(tasks.loc[instruction, "task_index"])
    root = Path(snapshot_download(allow_patterns=["data/*/*.parquet", "meta/*"], **DATASET))
    data = pd.concat(pd.read_parquet(p) for p in sorted(root.glob("data/*/*.parquet")))
    data = data[data["task_index"] == task_index]
    first = data[data["frame_index"] == 0].sort_values("episode_index")
    eps = pd.concat(pd.read_parquet(p) for p in sorted(root.glob("meta/episodes/*/*.parquet")))
    ep = eps[eps["episode_index"] == int(first["episode_index"].iloc[0])].iloc[0]
    return {
        "n_episodes": len(first),
        "first_states": np.stack(first["observation.state"].to_numpy()),
        "all_states": np.stack(data["observation.state"].to_numpy()),
        "episode_lengths": data.groupby("episode_index").size().to_numpy(),
        "video_ref": ep,
    }


def dataset_first_image(ep, key: str) -> np.ndarray:
    import av
    from huggingface_hub import hf_hub_download

    chunk, file = int(ep[f"videos/{key}/chunk_index"]), int(ep[f"videos/{key}/file_index"])
    path = hf_hub_download(
        filename=f"videos/{key}/chunk-{chunk:03d}/file-{file:03d}.mp4", **DATASET
    )
    t0 = float(ep[f"videos/{key}/from_timestamp"])
    with av.open(path) as container:
        stream = container.streams.video[0]
        container.seek(int(t0 / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            if frame.time >= t0 - 1e-4:
                return frame.to_ndarray(format="rgb24")
    raise RuntimeError("frame not found")


def env_observation(suite: str, task_id: int, init_state: int = 0):
    env_cfg = LiberoEnvConfig(task=suite, task_ids=[task_id])
    vec_env = make_env(env_cfg, n_envs=1, use_async_envs=False)[suite][task_id]
    env = vec_env.envs[0]
    env.init_state_id = init_state
    obs, _ = vec_env.reset(seed=[1000])
    env_pre, _ = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=None)
    o = env_pre(preprocess_observation(obs))
    instruction = env.task_description
    vec_env.close()
    images = {
        k: (v[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        for k, v in o.items()
        if k.startswith("observation.images.")
    }
    return instruction, o["observation.state"][0].cpu().numpy(), images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--task-id", type=int, default=0)
    args = ap.parse_args()

    instruction, env_state, env_images = env_observation(args.suite, args.task_id)
    ds = dataset_task_frames(instruction)
    mean, std = ds["first_states"].mean(0), ds["first_states"].std(0) + 1e-6
    z_first = (env_state - mean) / std
    z_all = (env_state - ds["all_states"].mean(0)) / (ds["all_states"].std(0) + 1e-6)

    np.set_printoptions(precision=3, suppress=True)
    print(f"instruction: {instruction}")
    print(
        f"training episodes for this task: {ds['n_episodes']}, "
        f"length {ds['episode_lengths'].min()}-{ds['episode_lengths'].max()} "
        f"(mean {ds['episode_lengths'].mean():.0f})"
    )
    print("state dims: eef_pos(3) eef_axis_angle(3) gripper_qpos(2)")
    print(f"env reset state      : {env_state}")
    print(f"dataset frame0 mean  : {mean}")
    print(f"dataset frame0 std   : {std}")
    print(f"z vs frame0 states   : {z_first}")
    print(f"z vs all task states : {z_all}")

    from PIL import Image

    out = ROOT / "results" / "diag"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"obs_match_{args.suite}_{args.task_id}"
    tiles, report_images = [], {}
    for key in sorted(env_images):
        env_img = env_images[key]
        ds_img = dataset_first_image(ds["video_ref"], key)
        report_images[key] = {
            "env_shape": list(env_img.shape),
            "dataset_shape": list(ds_img.shape),
            "env_mean_rgb": env_img.reshape(-1, 3).mean(0).round(1).tolist(),
            "dataset_mean_rgb": ds_img.reshape(-1, 3).mean(0).round(1).tolist(),
        }
        print(key, report_images[key])
        size = (256, 256)
        tiles.append(
            np.concatenate(
                [
                    np.asarray(Image.fromarray(env_img).resize(size)),
                    np.asarray(Image.fromarray(ds_img).resize(size)),
                ],
                axis=1,
            )
        )
    Image.fromarray(np.concatenate(tiles, axis=0)).save(out / f"{stem}.png")
    (out / f"{stem}.json").write_text(
        json.dumps(
            {
                "suite": args.suite,
                "task_id": args.task_id,
                "instruction": instruction,
                "n_training_episodes": ds["n_episodes"],
                "training_episode_length": {
                    "min": int(ds["episode_lengths"].min()),
                    "max": int(ds["episode_lengths"].max()),
                    "mean": float(ds["episode_lengths"].mean()),
                },
                "env_reset_state": env_state.tolist(),
                "dataset_frame0_state_mean": mean.tolist(),
                "dataset_frame0_state_std": std.tolist(),
                "z_vs_frame0": z_first.tolist(),
                "z_vs_all_task_states": z_all.tolist(),
                "images": report_images,
            },
            indent=2,
        )
    )
    print(f"saved {out / stem}.png (left: env as the policy sees it, right: training frame)")


if __name__ == "__main__":
    main()
