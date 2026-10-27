"""Stage-level latency breakdown of one SmolVLA action-chunk inference.

SmolVLA inference = one prefix pass (vision encoder per camera -> connector -> language model,
which fills the KV cache) followed by ``num_steps`` flow-matching denoise steps that only run
the action expert against that cache. We time each stage by wrapping the module methods and
synchronizing CUDA around them, so the numbers are wall-clock per stage (sync adds a little
overhead; compare stages with each other, use the end-to-end number for absolute latency).
"""

import time
from collections import defaultdict
from contextlib import contextmanager

import torch


class StageTimer:
    def __init__(self):
        self.times: dict[str, list[float]] = defaultdict(list)
        self._patches: list[tuple[object, str, object]] = []

    def wrap(self, obj, method: str, stage: str) -> None:
        original = getattr(obj, method)

        def timed(*args, **kwargs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = original(*args, **kwargs)
            torch.cuda.synchronize()
            self.times[stage].append((time.perf_counter() - t0) * 1000)
            return out

        setattr(obj, method, timed)
        self._patches.append((obj, method, original))

    def restore(self) -> None:
        for obj, method, original in reversed(self._patches):
            setattr(obj, method, original)
        self._patches.clear()

    def reset(self) -> None:
        self.times.clear()


@contextmanager
def smolvla_stage_timer(policy):
    """Times: vision encoder, connector, embed_prefix (all prefix embeddings),
    vlm forward (prefix pass + every denoise step), denoise_step, sample_actions (total)."""
    model = policy.model
    vlm = model.vlm_with_expert.get_vlm_model()
    timer = StageTimer()
    timer.wrap(vlm.vision_model, "forward", "vision encoder")
    timer.wrap(vlm.connector, "forward", "connector")
    timer.wrap(model, "embed_prefix", "embed_prefix")
    timer.wrap(model.vlm_with_expert, "forward", "vlm_with_expert.forward")
    timer.wrap(model, "denoise_step", "denoise_step")
    timer.wrap(model, "sample_actions", "sample_actions (total)")
    try:
        yield timer
    finally:
        timer.restore()


def summarize(times: dict[str, list[float]], n_iters: int, num_steps: int) -> dict[str, dict]:
    """Per-chunk median-ish summary (mean over iterations of the per-iteration sum)."""
    rows = {}
    for stage, ts in times.items():
        calls = len(ts) / n_iters
        rows[stage] = {"calls_per_chunk": calls, "ms_per_chunk": sum(ts) / n_iters}
    # vlm_with_expert.forward is called once for the prefix and once per denoise step.
    fwd = times.get("vlm_with_expert.forward", [])
    if fwd:
        per_iter = len(fwd) // n_iters
        prefix = [fwd[i * per_iter] for i in range(n_iters)]
        rows["prefix LM pass (KV cache)"] = {
            "calls_per_chunk": 1,
            "ms_per_chunk": sum(prefix) / n_iters,
        }
        rows["vlm_with_expert.forward"]["ms_per_chunk"] -= rows["prefix LM pass (KV cache)"][
            "ms_per_chunk"
        ]
        rows["expert forward (denoise)"] = rows.pop("vlm_with_expert.forward")
        assert rows["expert forward (denoise)"]["calls_per_chunk"] - 1 == num_steps
        rows["expert forward (denoise)"]["calls_per_chunk"] = num_steps
    return rows
