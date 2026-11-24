"""Closed-loop LIBERO evaluation harness.

Same pipeline as ``lerobot-eval`` (env -> preprocess_observation -> LIBERO env processor ->
policy preprocessor -> select_action -> postprocessor -> env postprocessor), but with an
episode loop we own, so that every episode is recorded on its own:

- the LIBERO init state is set explicitly (episode k always uses init state k), so two
  policies can be compared on identical starts and an interrupted run can resume;
- each record holds success, episode length and per-chunk inference latency;
- records are appended to a JSONL file as soon as an episode ends.

``run_episode`` also carries the experiment hooks: instruction replacement, judging another
task's goal in the same scene, and action-chunk execution under inference latency.
"""

import json
import os
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from vla_lite.chunk_exec import ChunkScheduler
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
    policy_transform: Callable[[torch.nn.Module], object] | None = None,
) -> Pipeline:
    """policy_overrides: config fields to change at eval time, e.g. {"n_action_steps": 10}.

    policy_transform: called once with the loaded policy to modify it in place (quantization).
    """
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
    if policy_transform is not None:
        policy_transform(policy)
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


def goal_reached(inner_env, goal_state: list) -> bool:
    """Evaluate a parsed BDDL goal (conjunction of predicates) on a LIBERO problem env."""
    return all(inner_env._eval_predicate(state) for state in goal_state)


def run_episode(
    pipe: Pipeline,
    vec_env,
    init_state: int,
    seed: int,
    instruction: str | None = None,
    alt_goal: list | None = None,
    delay: int | None = None,
) -> dict:
    """One rollout on a batch-1 SyncVectorEnv from a fixed LIBERO init state.

    instruction: text given to the policy instead of the task's own instruction. Success is
        still judged by the task's own goal.
    alt_goal: parsed goal of another task in the same scene. The episode also ends when that
        goal is reached, recorded as ``alt_success`` ("did what the other instruction says").
    delay: None runs LeRobot's own action queue (``select_action``). An integer runs the chunk
        scheduler: a chunk is requested every ``n_action_steps`` steps and arrives ``delay``
        control steps later (see chunk_exec). delay=0 must reproduce the queue exactly.
    """
    env = vec_env.envs[0]
    env.init_state_id = init_state
    max_steps = env._max_episode_steps
    task = env.task_description if instruction is None else instruction

    torch.manual_seed(seed)
    np.random.seed(seed)
    pipe.policy.reset()
    obs, _ = vec_env.reset(seed=[seed])

    inner = env._env.env if alt_goal is not None else None
    alt_success: bool | None = None
    if alt_goal is not None:
        try:
            # A goal that already holds at the start, or that names objects missing from this
            # scene, cannot tell us anything.
            alt_success = None if goal_reached(inner, alt_goal) else False
        except KeyError:
            alt_success = None
        if alt_success is None:
            alt_goal = None

    scheduler = None
    if delay is not None:
        scheduler = ChunkScheduler(horizon=pipe.policy.config.n_action_steps, delay=delay)

    chunk_ms: list[float] = []
    success = False
    steps = 0
    t_start = time.perf_counter()
    amp = torch.autocast("cuda") if pipe.use_amp else nullcontext()

    def batch_from(observation):
        o = preprocess_observation(observation)
        o["task"] = [task]
        return pipe.pre(pipe.env_pre(o))

    def infer_chunk():
        """Full action chunk [chunk_size, action_dim] in env units, from the current obs."""
        t0 = time.perf_counter()
        with torch.inference_mode(), amp:
            chunk = pipe.policy.predict_action_chunk(batch_from(obs))
        torch.cuda.synchronize()
        chunk_ms.append((time.perf_counter() - t0) * 1000)
        chunk = pipe.env_post({ACTION: pipe.post(chunk)})[ACTION]
        return chunk.to("cpu", torch.float32).numpy()[0]

    for steps in range(1, max_steps + 1):
        if scheduler is None:
            o = batch_from(obs)
            new_chunk = len(pipe.policy._queues[ACTION]) == 0
            t0 = time.perf_counter()
            with torch.inference_mode(), amp:
                action = pipe.policy.select_action(o)
            if new_chunk:
                torch.cuda.synchronize()
                chunk_ms.append((time.perf_counter() - t0) * 1000)
            action = pipe.env_post({ACTION: pipe.post(action)})[ACTION].to("cpu").numpy()
        else:
            action = scheduler.step(steps - 1, infer_chunk)[None]

        obs, _, terminated, truncated, info = vec_env.step(action)
        if _is_success(info):
            success = True
        if alt_goal is not None and goal_reached(inner, alt_goal):
            alt_success = True
        if terminated[0] or truncated[0] or success or alt_success:
            break

    record = {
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
    if alt_success is not None:
        record["alt_success"] = alt_success
    if scheduler is not None:
        record["delay"] = delay
        record["max_staleness"] = scheduler.max_staleness
    return record


def load_done(jsonl: Path) -> set[tuple[str, int, int]]:
    if not jsonl.exists():
        return set()
    done = set()
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            done.add((r["suite"], r["task_id"], r["init_state"]))
    return done


def wrong_instructions(suite: str, task_ids: list[int]) -> dict[int, tuple[str, list]]:
    """task_id -> (instruction, parsed goal) of the next task in the same suite."""
    from lerobot.envs.libero import _get_suite
    from libero.libero import get_libero_path
    from libero.libero.envs.bddl_utils import robosuite_parse_problem

    tasks = _get_suite(suite).tasks
    out = {}
    for t in task_ids:
        other = tasks[(t + 1) % len(tasks)]
        bddl = os.path.join(get_libero_path("bddl_files"), other.problem_folder, other.bddl_file)
        out[t] = (other.language, robosuite_parse_problem(bddl)["goal_state"])
    return out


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
    delay: int | None = None,
    policy_transform: Callable[[torch.nn.Module], object] | None = None,
) -> Pipeline:
    """env_overrides: LiberoEnv config fields, e.g. {"observation_height": 256}.

    instruction_mode: "original", "empty" (no text), or "wrong" (the next task's instruction
    from the same suite). Success is always judged by the episode's own task; with "wrong",
    reaching the other task's goal is recorded as ``alt_success`` where the scene allows it.
    delay / policy_transform: see run_episode / build_pipeline.
    """
    if instruction_mode not in ("original", "empty", "wrong"):
        raise ValueError(f"unknown instruction_mode {instruction_mode!r}")
    env_cfg = LiberoEnvConfig(task=suite, task_ids=task_ids, **(env_overrides or {}))
    pipe = pipe or build_pipeline(
        model, env_cfg, policy_overrides=policy_overrides, policy_transform=policy_transform
    )
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)[suite]
    instructions: dict[int, str | None] = dict.fromkeys(task_ids)
    alt_goals: dict[int, list | None] = dict.fromkeys(task_ids)
    if instruction_mode == "empty":
        instructions = dict.fromkeys(task_ids, "")
    elif instruction_mode == "wrong":
        for task_id, (text, goal) in wrong_instructions(suite, task_ids).items():
            instructions[task_id], alt_goals[task_id] = text, goal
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
                    alt_goal=alt_goals[task_id],
                    delay=delay,
                )
                rec = {"suite": suite, "task_id": task_id, **rec}
                with jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                outcome = "OK  " if rec["success"] else "ALT " if rec.get("alt_success") else "FAIL"
                log(
                    f"{suite} task {task_id} ep {ep}: {outcome} "
                    f"steps={rec['steps']} chunk={np.median(rec['chunk_ms']):.0f}ms "
                    f"wall={rec['wall_s']:.1f}s"
                )
    finally:
        for vec_env in envs.values():
            vec_env.close()
    return pipe
