"""Minimal reader for the LIBERO training set on the Hub (lerobot/libero, dataset format v3.0).

Reads the parquet tables directly and decodes video frames with PyAV, so offline analyses
need neither the simulator nor LeRobot's dataset/video stack.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from vla_lite.libero_utils import prepare_libero

REPO = {"repo_id": "lerobot/libero", "repo_type": "dataset"}
IMAGE_KEYS = ("observation.images.image", "observation.images.image2")
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


@lru_cache(maxsize=1)
def _root() -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(allow_patterns=["data/*/*.parquet", "meta/*"], **REPO))


@lru_cache(maxsize=1)
def frames() -> pd.DataFrame:
    """One row per frame: observation.state, action, episode_index, frame_index, task_index."""
    return pd.concat(pd.read_parquet(p) for p in sorted(_root().glob("data/*/*.parquet")))


@lru_cache(maxsize=1)
def episodes() -> pd.DataFrame:
    eps = pd.concat(pd.read_parquet(p) for p in sorted(_root().glob("meta/episodes/*/*.parquet")))
    eps = eps[[c for c in eps.columns if not c.startswith("stats/")]]
    return eps.set_index("episode_index")


@lru_cache(maxsize=1)
def task_index_by_instruction() -> dict[str, int]:
    tasks = pd.read_parquet(_root() / "meta" / "tasks.parquet")
    return {str(k): int(v) for k, v in tasks["task_index"].items()}


@lru_cache(maxsize=1)
def suite_instructions() -> dict[str, list[str]]:
    """Suite name -> instruction of task 0..9 (from the LIBERO benchmark definition)."""
    prepare_libero()
    from libero.libero import benchmark

    bench = benchmark.get_benchmark_dict()
    return {s: [bench[s]().get_task(i).language for i in range(10)] for s in SUITES}


def episodes_of_task(suite: str, task_id: int) -> list[int]:
    task_index = task_index_by_instruction()[suite_instructions()[suite][task_id]]
    df = frames()
    return sorted(df.loc[df["task_index"] == task_index, "episode_index"].unique().tolist())


def episode_arrays(episode_index: int) -> tuple[np.ndarray, np.ndarray]:
    """(states [T, 8], actions [T, 7]) of one episode, in frame order."""
    df = frames()
    ep = df[df["episode_index"] == episode_index].sort_values("frame_index")
    return np.stack(ep["observation.state"].to_numpy()), np.stack(ep["action"].to_numpy())


def decode_frames(episode_index: int, key: str, frame_indices: list[int], fps: float = 10.0):
    """RGB uint8 frames {frame_index: [H, W, 3]} of one episode / camera."""
    import av
    from huggingface_hub import hf_hub_download

    ep = episodes().loc[episode_index]
    chunk, file = int(ep[f"videos/{key}/chunk_index"]), int(ep[f"videos/{key}/file_index"])
    path = hf_hub_download(filename=f"videos/{key}/chunk-{chunk:03d}/file-{file:03d}.mp4", **REPO)
    t0 = float(ep[f"videos/{key}/from_timestamp"])
    wanted = {round(t0 + i / fps, 4): i for i in sorted(frame_indices)}
    out: dict[int, np.ndarray] = {}
    with av.open(path) as container:
        stream = container.streams.video[0]
        container.seek(int(min(wanted) / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            t = round(float(frame.time), 4)
            # tolerate timestamp rounding: match the nearest wanted time within half a frame
            hit = next((w for w in wanted if abs(w - t) < 0.5 / fps), None)
            if hit is not None and wanted[hit] not in out:
                out[wanted[hit]] = frame.to_ndarray(format="rgb24")
            if len(out) == len(wanted) or t > max(wanted) + 1.0:
                break
    missing = set(frame_indices) - set(out)
    if missing:
        raise RuntimeError(f"episode {episode_index} {key}: frames not decoded: {sorted(missing)}")
    return out
