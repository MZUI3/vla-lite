"""ChunkScheduler timing, with chunks that record when they were requested."""

import sys
from collections import deque
from itertools import pairwise
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vla_lite.chunk_exec import ChunkScheduler

CHUNK = 50


def rollout(horizon: int, delay: int, steps: int = 100):
    """Each action is (t_req, index): the request step of its chunk and its position in it."""
    scheduler = ChunkScheduler(horizon, delay)
    now = {"t": 0}

    def infer():
        return [(now["t"], i) for i in range(CHUNK)]

    out = []
    for t in range(steps):
        now["t"] = t
        out.append(scheduler.step(t, infer))
    return out, scheduler


@pytest.mark.parametrize("horizon", [1, 5, 10, 50])
def test_zero_delay_matches_action_queue(horizon):
    """delay=0 must equal LeRobot's select_action queue with n_action_steps=horizon."""
    executed, scheduler = rollout(horizon, delay=0)

    queue, expected = deque(), []
    for t in range(len(executed)):
        if not queue:
            queue.extend((t, i) for i in range(horizon))
        expected.append(queue.popleft())

    assert executed == expected
    assert scheduler.n_requests == -(-len(executed) // horizon)


@pytest.mark.parametrize(("horizon", "delay"), [(10, 2), (10, 4), (10, 10), (20, 10), (5, 4)])
def test_every_action_targets_its_own_step(horizon, delay):
    """Action i of a chunk requested at t_req is meant for step t_req + i, never another."""
    executed, _ = rollout(horizon, delay)
    for t, (t_req, index) in enumerate(executed):
        assert t_req + index == t


@pytest.mark.parametrize(("horizon", "delay"), [(10, 2), (10, 4), (10, 10), (20, 10)])
def test_new_chunk_is_used_only_after_delay(horizon, delay):
    executed, scheduler = rollout(horizon, delay)
    for t, (t_req, _) in enumerate(executed):
        if t_req > 0:  # the first chunk is available at once
            assert t - t_req >= delay
    # the previous chunk is executed up to action horizon + delay - 1
    assert scheduler.max_staleness == horizon + delay - 1
    # requests still go out every `horizon` steps while delay <= horizon
    assert {t_req for t_req, _ in executed} <= set(range(0, len(executed), horizon))


def test_delay_longer_than_horizon_never_overlaps_inference():
    """One model: a new request waits until the previous chunk has arrived."""
    executed, _ = rollout(horizon=5, delay=12, steps=80)
    requests = sorted({t_req for t_req, _ in executed})
    assert all(b - a >= 12 for a, b in pairwise(requests[1:]))
    for t, (t_req, index) in enumerate(executed):
        assert t_req + index == t


def test_chunk_exhaustion_is_an_error():
    scheduler = ChunkScheduler(horizon=40, delay=20)
    with pytest.raises(IndexError):
        for t in range(100):
            scheduler.step(t, lambda: list(range(CHUNK)))
