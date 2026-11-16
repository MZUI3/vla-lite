"""Why is closed-loop success below the reported level? Change one eval setting at a time.

uv run python scripts/diag_eval_gap.py                       # default conditions
uv run python scripts/diag_eval_gap.py --conditions base nact10 nact1 hfvla
uv run python scripts/diag_eval_gap.py --report-only

Every condition runs the same episodes (suite / task / init state / seed), so conditions are
compared pairwise against `base` with an exact McNemar test. Resumable per condition.
Writes results/diag/eval_gap/<condition>/episodes.jsonl and results/diag/eval_gap/summary.json.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla_lite.eval_report import load_records
from vla_lite.stats import paired_compare, rate_summary

BASE_MODEL = "lerobot/smolvla_libero"
MAX_STEPS = {"libero_spatial": 280, "libero_object": 280, "libero_goal": 300, "libero_10": 520}

# One change each, relative to `base` (the checkpoint's own config + LeRobot env defaults).
CONDITIONS = {
    "base": {"why": "checkpoint defaults: all 50 actions of a chunk run open-loop, 360px render"},
    "nact10": {"policy": {"n_action_steps": 10}, "why": "replan every 10 steps (0.5 s)"},
    "nact1": {"policy": {"n_action_steps": 1}, "why": "replan every step (slow)"},
    "obs256": {
        "env": {"observation_height": 256, "observation_width": 256},
        "why": "render at the training-data resolution (256px) instead of 360px",
    },
    "long": {"episode_scale": 2, "why": "2x step limit: are failures timeouts or dead ends?"},
    "hfvla": {
        "model": "HuggingFaceVLA/smolvla_libero",
        "why": "other public checkpoint at its own defaults (n_action_steps=1, full-depth VLM)",
    },
}
DEFAULT_CONDITIONS = ["base", "nact10", "obs256", "long"]


def run_condition(name: str, args, out: Path) -> None:
    from vla_lite.eval_libero import evaluate_suite

    cond = CONDITIONS[name]
    pipe = None
    for suite in args.suites:
        env = dict(cond.get("env", {}))
        if "episode_scale" in cond:
            env["episode_length"] = MAX_STEPS[suite] * cond["episode_scale"]
        pipe = evaluate_suite(
            cond.get("model", BASE_MODEL),
            suite,
            args.tasks,
            args.n_episodes,
            out / name / "episodes.jsonl",
            pipe=pipe,
            policy_overrides=cond.get("policy"),
            env_overrides=env,
            log=lambda msg, name=name: print(f"[{name}] {msg}", flush=True),
        )
    del pipe


def report(out: Path) -> dict:
    runs = {}
    for name in CONDITIONS:
        path = out / name / "episodes.jsonl"
        if path.exists():
            runs[name] = {
                (r["suite"], r["task_id"], r["init_state"]): r for r in load_records(path)
            }
    summary = {}
    base = runs.get("base", {})
    print(f"{'condition':10s} {'success':>8s} {'95% CI':>15s} {'n':>4s}   vs base (paired)")
    for name, recs in runs.items():
        ok = [r["success"] for r in recs.values()]
        s = rate_summary(sum(ok), len(ok))
        s["why"] = CONDITIONS[name]["why"]
        s["mean_chunks_per_episode"] = sum(r["n_chunks"] for r in recs.values()) / max(1, len(recs))
        line = f"{name:10s} {100 * s['rate']:8.1f} [{100 * s['ci95'][0]:5.1f}, {100 * s['ci95'][1]:5.1f}] {s['n']:4d}"
        shared = sorted(set(recs) & set(base))
        if name != "base" and shared:
            pc = paired_compare(
                [base[k]["success"] for k in shared], [recs[k]["success"] for k in shared]
            )
            s["vs_base"] = pc
            line += f"   fixed {pc['only_b']}, broke {pc['only_a']} of {pc['n']} (p={pc['p_value']:.3f})"
        summary[name] = s
        print(line)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=DEFAULT_CONDITIONS, choices=list(CONDITIONS))
    ap.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_10"])
    ap.add_argument("--tasks", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n-episodes", type=int, default=20)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    out = ROOT / "results" / "diag" / "eval_gap"
    if not args.report_only:
        for name in args.conditions:
            run_condition(name, args, out)
    report(out)


if __name__ == "__main__":
    main()
