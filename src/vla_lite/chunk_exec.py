"""Action-chunk execution under inference latency.

A chunk policy predicts actions for steps t_req, t_req+1, ... from the observation at t_req.
In simulation the world waits for inference, so the chunk is usable at once. On a robot it is
not: while the model computes for ``delay`` control steps, the robot keeps executing the
previous chunk, and when the new chunk arrives its first ``delay`` actions are already in the
past and are skipped.

``ChunkScheduler`` reproduces that timing inside a paused simulator. It has no dependency on
torch or the environment, so its behaviour can be tested in isolation.

Timing rules:
- A new chunk is requested every ``horizon`` steps, but never while one is still computing.
- The first chunk is available immediately: the robot does not move before it has a plan.
- A chunk requested at t_req becomes usable at t_req + delay; from then on, step t executes
  its action number (t - t_req).
- With delay = 0 this is exactly "execute the first ``horizon`` actions of every chunk",
  i.e. the usual ``n_action_steps = horizon`` behaviour.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass


@dataclass
class _Chunk:
    actions: Sequence
    t_req: int
    t_avail: int


class ChunkScheduler:
    def __init__(self, horizon: int, delay: int = 0):
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        if delay < 0:
            raise ValueError(f"delay must be >= 0, got {delay}")
        self.horizon = horizon
        self.delay = delay
        self.reset()

    def reset(self) -> None:
        self._current: _Chunk | None = None
        self._pending: _Chunk | None = None
        self._last_request: int | None = None
        self.n_requests = 0
        self.max_staleness = 0  # largest (t - t_req) of any executed action

    def step(self, t: int, infer: Callable[[], Sequence]):
        """Action to execute at control step ``t``.

        ``infer`` computes a chunk from the observation at step ``t``; it is called only on
        steps where a new chunk is requested.
        """
        if self._pending is not None and t >= self._pending.t_avail:
            self._current, self._pending = self._pending, None

        due = self._last_request is None or t - self._last_request >= self.horizon
        if due and self._pending is None:
            first = self._current is None
            chunk = _Chunk(infer(), t_req=t, t_avail=t if first else t + self.delay)
            self._last_request = t
            self.n_requests += 1
            if chunk.t_avail <= t:
                self._current = chunk
            else:
                self._pending = chunk

        index = t - self._current.t_req
        if index >= len(self._current.actions):
            raise IndexError(
                f"chunk exhausted: step {t} needs action {index} of a chunk requested at "
                f"{self._current.t_req} (horizon={self.horizon}, delay={self.delay}, "
                f"chunk length={len(self._current.actions)})"
            )
        self.max_staleness = max(self.max_staleness, index)
        return self._current.actions[index]
