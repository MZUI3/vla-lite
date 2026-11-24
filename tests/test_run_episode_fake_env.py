"""run_episode on a fake LIBERO-shaped env: real policy and processors, no simulator.

Needs a CUDA GPU and downloads lerobot/smolvla_libero on first run; skipped otherwise.
The fake env returns observations in LIBERO's format and makes them depend on the actions
taken so far, so a different action sequence leads to different observations.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vla_lite.eval_libero import LiberoEnvConfig, build_pipeline, run_episode
from vla_lite.quantize import fake_quantize_weights

MODEL = "lerobot/smolvla_libero"
STEPS = 45


class FakeInnerEnv:
    """Stands in for the LIBERO problem env: one predicate, true once enough steps passed."""

    def __init__(self, owner):
        self.owner = owner

    def _eval_predicate(self, state):
        if state[1] == "missing_object":
            raise KeyError(state[1])
        return self.owner.t >= int(state[1])


class FakeLiberoEnv:
    task_description = "put the bowl on the plate"
    _max_episode_steps = STEPS

    def __init__(self):
        self.init_state_id = 0
        self.actions: list[np.ndarray] = []
        self._env = type("Wrapper", (), {"env": FakeInnerEnv(self)})()
        self.t = 0

    def _obs(self):
        drift = np.sum(self.actions, axis=0) if self.actions else np.zeros(7)
        rng = np.random.default_rng(self.init_state_id)
        base = rng.integers(0, 255, size=(1, 64, 64, 3), dtype=np.uint8)
        shift = int(abs(drift[:3].sum()) * 1000) % 64
        image = np.roll(base, shift, axis=2)
        pos = (0.1 * np.tanh(drift[:3]))[None].astype(np.float64)
        return {
            "pixels": {"image": image, "image2": image[:, ::-1].copy()},
            "robot_state": {
                "eef": {
                    "pos": pos,
                    "quat": np.array([[0.0, 0.0, 0.0, 1.0]]),
                    "mat": np.eye(3)[None],
                },
                "gripper": {"qpos": np.array([[0.02, -0.02]]), "qvel": np.zeros((1, 2))},
                "joints": {"pos": np.zeros((1, 7)), "vel": np.zeros((1, 7))},
            },
        }


class FakeVecEnv:
    def __init__(self):
        self.envs = [FakeLiberoEnv()]

    def reset(self, seed=None):
        env = self.envs[0]
        env.actions, env.t = [], 0
        return env._obs(), {}

    def step(self, action):
        env = self.envs[0]
        assert action.shape == (1, 7), action.shape
        env.actions.append(np.asarray(action[0], dtype=np.float64))
        env.t += 1
        return env._obs(), 0.0, np.array([False]), np.array([False]), {}


@pytest.fixture(scope="module")
def pipe():
    env_cfg = LiberoEnvConfig(task="libero_spatial", task_ids=[0])
    return build_pipeline(MODEL, env_cfg, policy_overrides={"n_action_steps": 10})


def rollout(pipe, **kwargs):
    vec_env = FakeVecEnv()
    record = run_episode(pipe, vec_env, init_state=3, seed=1003, **kwargs)
    return np.stack(vec_env.envs[0].actions), record


def test_zero_delay_reproduces_action_queue(pipe):
    """The chunk scheduler with delay=0 must give bit-identical actions to select_action."""
    queue_actions, queue_rec = rollout(pipe)
    sched_actions, sched_rec = rollout(pipe, delay=0)
    assert queue_actions.shape == (STEPS, 7)
    assert np.array_equal(queue_actions, sched_actions)
    assert queue_rec["n_chunks"] == sched_rec["n_chunks"] == 5


def test_rollout_is_deterministic(pipe):
    a, _ = rollout(pipe)
    b, _ = rollout(pipe)
    assert np.array_equal(a, b)


def test_delay_changes_actions_only_after_first_chunk(pipe):
    base, _ = rollout(pipe, delay=0)
    delayed, rec = rollout(pipe, delay=4)
    assert np.array_equal(base[:10], delayed[:10])  # first chunk has no delay
    assert not np.array_equal(base, delayed)
    assert rec["delay"] == 4 and rec["max_staleness"] == 13


def test_instruction_changes_actions(pipe):
    base, base_rec = rollout(pipe)
    other, rec = rollout(pipe, instruction="open the middle drawer of the cabinet")
    assert rec["instruction"] != base_rec["instruction"]
    assert rec["task"] == base_rec["task"]
    assert not np.array_equal(base, other)


def test_alt_goal_ends_episode(pipe):
    _, rec = rollout(pipe, alt_goal=[["after", "20"]])
    assert rec["alt_success"] is True and rec["steps"] == 20 and rec["success"] is False
    _, rec = rollout(pipe, alt_goal=[["after", "0"]])  # already true at the start: unusable
    assert "alt_success" not in rec and rec["steps"] == STEPS
    _, rec = rollout(pipe, alt_goal=[["on", "missing_object"]])  # not in this scene
    assert "alt_success" not in rec and rec["steps"] == STEPS


def test_quantization_changes_only_the_named_component():
    env_cfg = LiberoEnvConfig(task="libero_spatial", task_ids=[0])
    info = {}
    quant = build_pipeline(
        MODEL,
        env_cfg,
        policy_overrides={"n_action_steps": 10},
        policy_transform=lambda p: info.update(fake_quantize_weights(p, "expert", 4)),
    )
    reference = build_pipeline(MODEL, env_cfg, policy_overrides={"n_action_steps": 10})
    changed = {
        name.split(".lm_expert.")[0] + ".lm_expert" if "lm_expert" in name else name
        for (name, a), (_, b) in zip(
            reference.policy.named_parameters(), quant.policy.named_parameters(), strict=True
        )
        if not torch.equal(a, b)
    }
    assert len(changed) == 1 and next(iter(changed)).endswith("lm_expert")
    assert info["layers"] > 0 and 0.01 < info["relative_weight_error"] < 0.5
    base, _ = rollout(reference)
    quantized, _ = rollout(quant)
    assert not np.array_equal(base, quantized)
