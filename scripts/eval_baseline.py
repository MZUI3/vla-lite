"""Closed-loop LIBERO baseline: success rate with 95% Wilson CIs per task / suite.

uv run python scripts/eval_baseline.py --model lerobot/smolvla_libero --n-episodes 50
uv run python scripts/eval_baseline.py --suites libero_spatial --tasks 0 --n-episodes 5 --tag smoke

Episode k of every task starts from LIBERO init state k (paired comparisons across models).
Writes results/eval/<tag>/episodes.jsonl (appended per episode; rerunning resumes) and
results/eval/<tag>/summary.json. --summarize-only rebuilds the summary from the JSONL.
"""

import argparse
import importlib.metadata as md
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla_lite.eval_report import SUITE_ORDER, format_table, load_records, summarize


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:  # noqa: BLE001 - not a git checkout
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lerobot/smolvla_libero")
    ap.add_argument("--suites", nargs="+", default=SUITE_ORDER)
    ap.add_argument("--tasks", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--n-episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="actions executed per predicted chunk before re-observing (default: checkpoint config)",
    )
    ap.add_argument("--tag", default=None, help="results/eval/<tag>/ (default: model name)")
    ap.add_argument("--out-root", default=str(ROOT / "results" / "eval"))
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    tag = args.tag or args.model.replace("/", "_")
    policy_overrides = {}
    if args.n_action_steps is not None:
        policy_overrides["n_action_steps"] = args.n_action_steps
        if not args.tag:
            tag += f"__nact{args.n_action_steps}"
    out = Path(args.out_root) / tag
    jsonl = out / "episodes.jsonl"

    if not args.summarize_only:
        import torch

        from vla_lite.eval_libero import evaluate_suite

        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        out.mkdir(parents=True, exist_ok=True)
        meta = {
            "model": args.model,
            "suites": args.suites,
            "tasks": args.tasks,
            "n_episodes_per_task": args.n_episodes,
            "seed": args.seed,
            "policy_overrides": policy_overrides,
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "lerobot": md.version("lerobot"),
            "git_commit": git_commit(),
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2))

        pipe = None
        for suite in args.suites:
            pipe = evaluate_suite(
                args.model,
                suite,
                args.tasks,
                args.n_episodes,
                jsonl,
                seed=args.seed,
                pipe=pipe,
                policy_overrides=policy_overrides,
            )

    summary = summarize(load_records(jsonl))
    meta_path = out / "meta.json"
    if meta_path.exists():
        summary = {"meta": json.loads(meta_path.read_text()), **summary}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(format_table(summary))
    print(f"saved {out / 'summary.json'}")


if __name__ == "__main__":
    main()
