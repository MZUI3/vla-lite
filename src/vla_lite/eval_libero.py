"""Closed-loop LIBERO evaluation harness.

Same pipeline as ``lerobot-eval`` (env -> preprocess_observation -> LIBERO env processor ->
policy preprocessor -> select_action -> postprocessor -> env postprocessor), but with an
episode loop we own, so that every episode is recorded on its own:

- the LIBERO init state is set explicitly (episode k always uses init state k), so two
  policies can be compared on identical starts and an interrupted run can resume;
- each record holds success, episode length and per-chunk inference latency;
- records are appended to a JSONL file as soon as an episode ends.

Later experiments (latency injection, instruction swaps, rollout logging) hook into
``run_episode``.
"""

import json
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from vla_lite.libero_utils import prepare_libero

prepare_libero()

from lerobot.configs import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.envs.utils import preprocess_observation
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.utils.constants import ACTION

LIBERO_RENAME_MAP = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}


@dataclass
class Pipeline:
    policy: torch.nn.Module
    pre: object
    post: object
    env_pre: object
    env_post: object
    use_amp: bool


def resolve_model_path(model: str) -> str:
    """Hub repo id -> local snapshot dir (LeRobot's Path() mangles 'a/b' on Windows)."""
    if Path(model).is_dir():
        return model
    from huggingface_hub import snapshot_download

    return snapshot_download(model)


def build_pipeline(
    model: str,
    env_cfg: LiberoEnvConfig,
    rename_map: dict | None = None,
    policy_overrides: dict | None = None,
) -> Pipeline:
    """policy_overrides: config fields to change at eval time, e.g. {"n_action_steps": 10}."""
    # Same numerical settings as lerobot-eval, set here so every script that builds a pipeline
    # shares them. Rollouts are chaotic: with TF32 on vs. off, 9 of 120 same-seed episodes
    # changed outcome (docs/eval_gap.md), so paired comparisons need identical settings.
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    path = resolve_model_path(model)
    policy_cfg = PreTrainedConfig.from_pretrained(path)
    policy_cfg.pretrained_path = Path(path)
    for key, value in (policy_overrides or {}).items():
        if not hasattr(policy_cfg, key):
            raise AttributeError(f"{type(policy_cfg).__name__} has no field {key!r}")
        setattr(policy_cfg, key, value)
    if rename_map is None:
        # Checkpoints trained with LIBERO's own camera keys need no renaming.
        native = "observation.images.image" in policy_cfg.input_features
        rename_map = {} if native else LIBERO_RENAME_MAP
    policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg, rename_map=rename_map).eval()
    pre, post = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=path,
        preprocessor_overrides={
            "device_processor": {"device": str(policy.config.device)},
            "rename_observations_processor": {"rename_map": rename_map},
        },
    )
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)
    return Pipeline(policy, pre, post, env_pre, env_post, bool(policy_cfg.use_amp))


def _is_success(info: dict) -> bool:
    if "is_success" in info:
        return bool(np.asarray(info["is_success"]).reshape(-1)[0])
    final = info.get("final_info")
    if isinstance(final, dict) and "is_success" in final:
        return bool(np.asarray(final["is_success"]).reshape(-1)[0])
    return False


def run_episode(
    pipe: Pipeline, vec_env, init_state: int, seed: int, instruction: str | None = None
) -> dict:
    """One rollout on a batch-1 SyncVectorEnv from a fixed LIBERO init state.

    instruction: text given to the policy instead of the task's own instruction. Success is
    still judged by the task's own goal.
    """
    env = vec_env.envs[0]
    env.init_state_id = init_state
    max_steps = env._max_episode_steps
    task = env.task_description if instruction is None else instruction

    torch.manual_seed(seed)
    np.random.seed(seed)
    pipe.policy.reset()
    obs, _ = vec_env.reset(seed=[seed])

    chunk_ms: list[float] = []
    success = False
    steps = 0
    t_start = time.perf_counter()
    amp = torch.autocast("cuda") if pipe.use_amp else nullcontext()
    for steps in range(1, max_steps + 1):
        o = preprocess_observation(obs)
        o["task"] = [task]
        o = pipe.pre(pipe.env_pre(o))

        new_chunk = len(pipe.policy._queues[ACTION]) == 0
        t0 = time.perf_counter()
        with torch.inference_mode(), amp:
            action = pipe.policy.select_action(o)
        if new_chunk:
            torch.cuda.synchronize()
            chunk_ms.append((time.perf_counter() - t0) * 1000)

        action = pipe.env_post({ACTION: pipe.post(action)})[ACTION]
        obs, _, terminated, truncated, info = vec_env.step(action.to("cpu").numpy())
        if _is_success(info):
            success = True
        if terminated[0] or truncated[0] or success:
            break

    return {
        "task": env.task_description,
        "instruction": task,
        "init_state": init_state,
        "seed": seed,
        "success": success,
        "steps": steps,
        "max_steps": max_steps,
        "n_chunks": len(chunk_ms),
        "chunk_ms": [round(t, 2) for t in chunk_ms],
        "wall_s": round(time.perf_counter() - t_start, 2),
    }


def load_done(jsonl: Path) -> set[tuple[str, int, int]]:
    if not jsonl.exists():
        return set()
    done = set()
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            done.add((r["suite"], r["task_id"], r["init_state"]))
    return done


def evaluate_suite(
    model: str,
    suite: str,
    task_ids: list[int],
    n_episodes: int,
    jsonl: Path,
    seed: int = 1000,
    pipe: Pipeline | None = None,
    log=print,
    policy_overrides: dict | None = None,
    env_overrides: dict | None = None,
    instruction_mode: str = "original",
) -> Pipeline:
    """env_overrides: LiberoEnv config fields, e.g. {"observation_height": 256}.

    instruction_mode: "original", "empty" (no text), or "wrong" (the next task's instruction
    from the same suite). Success is always judged by the episode's own task.
    """
    if instruction_mode not in ("original", "empty", "wrong"):
        raise ValueError(f"unknown instruction_mode {instruction_mode!r}")
    env_cfg = LiberoEnvConfig(task=suite, task_ids=task_ids, **(env_overrides or {}))
    pipe = pipe or build_pipeline(model, env_cfg, policy_overrides=policy_overrides)
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)[suite]
    instructions: dict[int, str | None] = dict.fromkeys(task_ids)
    if instruction_mode == "empty":
        instructions = dict.fromkeys(task_ids, "")
    elif instruction_mode == "wrong":
        from lerobot.envs.libero import _get_suite

        suite_tasks = _get_suite(suite).tasks
        instructions = {t: suite_tasks[(t + 1) % len(suite_tasks)].language for t in task_ids}
    done = load_done(jsonl)
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    try:
        for task_id in task_ids:
            vec_env = envs[task_id]
            for ep in range(n_episodes):
                if (suite, task_id, ep) in done:
                    continue
                rec = run_episode(
                    pipe,
                    vec_env,
                    init_state=ep,
                    seed=seed + ep,
                    instruction=instructions[task_id],
                )
                rec = {"suite": suite, "task_id": task_id, **rec}
                with jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                log(
                    f"{suite} task {task_id} ep {ep}: {'OK  ' if rec['success'] else 'FAIL'} "
                    f"steps={rec['steps']} chunk={np.median(rec['chunk_ms']):.0f}ms "
                    f"wall={rec['wall_s']:.1f}s"
                )
    finally:
        for vec_env in envs.values():
            vec_env.close()
    return pipe
