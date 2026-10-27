"""Aggregate per-episode eval records (JSONL) into a summary with Wilson CIs."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from vla_lite.stats import rate_summary

SUITE_ORDER = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def load_records(jsonl: Path) -> list[dict]:
    return [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line]


def _latency(records: list[dict]) -> dict:
    chunks = [t for r in records for t in r["chunk_ms"]]
    if not chunks:
        return {}
    return {
        "chunk_ms_median": float(np.median(chunks)),
        "chunk_ms_p90": float(np.percentile(chunks, 90)),
        "n_chunks": len(chunks),
    }


def summarize(records: list[dict]) -> dict:
    by_suite: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_suite[r["suite"]].append(r)

    suites = {}
    for suite in sorted(by_suite, key=lambda s: SUITE_ORDER.index(s) if s in SUITE_ORDER else 99):
        recs = by_suite[suite]
        by_task: dict[int, list[dict]] = defaultdict(list)
        for r in recs:
            by_task[r["task_id"]].append(r)
        tasks = {}
        for tid in sorted(by_task):
            t = by_task[tid]
            tasks[str(tid)] = {
                "instruction": t[0]["task"],
                **rate_summary(sum(r["success"] for r in t), len(t)),
                "mean_steps_success": float(np.mean([r["steps"] for r in t if r["success"]]))
                if any(r["success"] for r in t)
                else None,
            }
        suites[suite] = {
            **rate_summary(sum(r["success"] for r in recs), len(recs)),
            **_latency(recs),
            "tasks": tasks,
        }

    # LIBERO convention: the headline number is the mean of the four suite success rates.
    suite_rates = [s["rate"] for s in suites.values()]
    overall = rate_summary(sum(r["success"] for r in records), len(records))
    overall["mean_of_suites"] = float(np.mean(suite_rates)) if suite_rates else 0.0
    overall.update(_latency(records))
    return {"overall": overall, "suites": suites}


def format_table(summary: dict) -> str:
    def pct(x):
        return f"{100 * x:5.1f}"

    lines = [f"{'suite':16s} {'success':>8s} {'95% CI':>15s} {'n':>5s} {'chunk ms':>9s}"]
    for name, s in summary["suites"].items():
        lo, hi = s["ci95"]
        lines.append(
            f"{name:16s} {pct(s['rate']):>8s} [{pct(lo)}, {pct(hi)}] {s['n']:5d} "
            f"{s.get('chunk_ms_median', 0):9.0f}"
        )
    o = summary["overall"]
    lo, hi = o["ci95"]
    lines.append(
        f"{'overall (pooled)':16s} {pct(o['rate']):>8s} [{pct(lo)}, {pct(hi)}] {o['n']:5d} "
        f"{o.get('chunk_ms_median', 0):9.0f}"
    )
    lines.append(f"{'mean of suites':16s} {pct(o['mean_of_suites']):>8s}")
    return "\n".join(lines)
