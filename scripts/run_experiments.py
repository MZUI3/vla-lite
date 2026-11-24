"""Paired closed-loop experiments against the n_action_steps=10 baseline.

uv run python scripts/run_experiments.py --groups check seed flow
uv run python scripts/run_experiments.py --groups delay quant lang exec
uv run python scripts/run_experiments.py --adhoc steps5_delay3:num_steps=5,delay=3
uv run python scripts/run_experiments.py --report-only

Every condition changes one thing relative to the baseline run and replays the same episodes
(suite / task / init state / seed), so each is compared pairwise with the baseline records in
results/eval/lerobot_smolvla_libero__nact10/ (exact McNemar test). Run on the machine that
produced the baseline: outcomes of individual episodes are only comparable on the same GPU
and numerical settings (docs/eval_gap.md).

Groups:
  check  rerun the baseline setting on one episode per task, through the normal action queue
         and through the chunk scheduler with zero delay; both must reproduce the baseline
  seed   same setting, different flow-matching noise seed -> run-to-run noise floor
  flow   fewer flow-matching denoise steps (10 -> 5, 3, 2, 1)
  delay  inference latency of 2 / 4 / 10 control steps (100 / 200 / 500 ms at 20 Hz)
  quant  weight quantization: everything at 8 bits; vision / LM / action expert at 4 bits
  lang   empty instruction / another task's instruction; success judged by the original task,
         and "did the other task instead" where tasks share a scene (LIBERO-Goal)
  exec   actions executed per chunk (10 -> 5, 20, 30)

--adhoc NAME:key=value,... adds a one-off condition. Keys: num_steps, n_action_steps, delay,
seed, quant (e.g. quant=expert:6), instruction (empty / wrong).

Resumable per condition. Writes results/exp/<condition>/episodes.jsonl and
results/exp/summary.json.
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

from vla_lite.eval_report import SUITE_ORDER, load_records
from vla_lite.stats import paired_compare, rate_summary

MODEL = "lerobot/smolvla_libero"
BASE_POLICY = {"n_action_steps": 10}
BASE_SEED = 1000
REFERENCE = ROOT / "results" / "eval" / "lerobot_smolvla_libero__nact10" / "episodes.jsonl"

# condition -> what differs from the baseline. Keys: policy (config overrides), seed,
# instruction ("empty" / "wrong"), delay (control steps), quant ("component:bits"),
# n_episodes (cap).
GROUPS = {
    "check": {"check": {"n_episodes": 1}, "check_async": {"n_episodes": 1, "delay": 0}},
    "seed": {"seed2000": {"seed": 2000}},
    "flow": {f"steps{k}": {"policy": {"num_steps": k}} for k in (5, 3, 2, 1)},
    "delay": {f"delay{d}": {"delay": d} for d in (2, 4, 10)},
    "quant": {
        "q_all8": {"quant": "all:8"},
        "q_vision4": {"quant": "vision:4"},
        "q_lm4": {"quant": "lm:4"},
        "q_expert4": {"quant": "expert:4"},
    },
    "lang": {"lang_empty": {"instruction": "empty"}, "lang_wrong": {"instruction": "wrong"}},
    "exec": {f"nact{k}": {"policy": {"n_action_steps": k}} for k in (5, 20, 30)},
}
CONDITIONS = {name: cond for group in GROUPS.values() for name, cond in group.items()}
POLICY_KEYS = ("num_steps", "n_action_steps")


def parse_adhoc(spec: str) -> tuple[str, dict]:
    """'steps5_delay3:num_steps=5,delay=3' -> ('steps5_delay3', {...condition...})."""
    name, _, body = spec.partition(":")
    if not name or not body:
        raise ValueError(f"--adhoc expects NAME:key=value,..., got {spec!r}")
    cond: dict = {}
    for item in body.split(","):
        key, _, value = item.partition("=")
        if key in POLICY_KEYS:
            cond.setdefault("policy", {})[key] = int(value)
        elif key in ("delay", "seed"):
            cond[key] = int(value)
        elif key in ("quant", "instruction"):
            cond[key] = value
        else:
            raise ValueError(f"unknown --adhoc key {key!r} in {spec!r}")
    return name, cond


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:  # noqa: BLE001 - not a git checkout
        return "unknown"


def run_condition(name: str, cond: dict, args, out: Path) -> None:
    import torch

    from vla_lite.eval_libero import evaluate_suite
    from vla_lite.quantize import fake_quantize_weights, parse_spec

    n_episodes = min(args.n_episodes, cond.get("n_episodes", args.n_episodes))
    policy = {**BASE_POLICY, **cond.get("policy", {})}
    cond_dir = out / name
    cond_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "condition": name,
        "model": MODEL,
        "policy_overrides": policy,
        "seed": cond.get("seed", BASE_SEED),
        "instruction_mode": cond.get("instruction", "original"),
        "delay_steps": cond.get("delay"),
        "quant": cond.get("quant"),
        "suites": args.suites,
        "tasks": args.tasks,
        "n_episodes_per_task": n_episodes,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "lerobot": md.version("lerobot"),
        "git_commit": git_commit(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    transform = None
    if cond.get("quant"):
        component, bits = parse_spec(cond["quant"])

        def transform(policy_module):
            meta["quant_info"] = fake_quantize_weights(policy_module, component, bits)
            print(f"[{name}] quantized: {meta['quant_info']}", flush=True)

    (cond_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    pipe = None
    for suite in args.suites:
        pipe = evaluate_suite(
            MODEL,
            suite,
            args.tasks,
            n_episodes,
            cond_dir / "episodes.jsonl",
            seed=cond.get("seed", BASE_SEED),
            pipe=pipe,
            policy_overrides=policy,
            instruction_mode=cond.get("instruction", "original"),
            delay=cond.get("delay"),
            policy_transform=transform,
            log=lambda msg, name=name: print(f"[{name}] {msg}", flush=True),
        )
    (cond_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    del pipe
    torch.cuda.empty_cache()


def _key(r: dict) -> tuple[str, int, int]:
    return (r["suite"], r["task_id"], r["init_state"])


def summarize_condition(recs: dict, ref: dict) -> dict:
    shared = sorted(set(recs) & set(ref))
    ok = [recs[k]["success"] for k in shared]
    ref_ok = [ref[k]["success"] for k in shared]
    s = rate_summary(sum(ok), len(ok))
    s["baseline_rate_same_episodes"] = sum(ref_ok) / max(1, len(ref_ok))
    s["vs_baseline"] = paired_compare(ref_ok, ok)
    s["same_outcome"] = sum(a == b for a, b in zip(ok, ref_ok, strict=True))
    s["same_steps"] = sum(recs[k]["steps"] == ref[k]["steps"] for k in shared)
    chunks = sorted(t for k in shared for t in recs[k]["chunk_ms"])
    s["chunk_ms_median"] = chunks[len(chunks) // 2] if chunks else None
    # "wrong instruction" runs: how often the policy did the instructed task instead
    judged = [recs[k] for k in shared if "alt_success" in recs[k]]
    if judged:
        s["instruction_followed"] = rate_summary(sum(r["alt_success"] for r in judged), len(judged))
        s["original_task_done_when_judged"] = sum(r["success"] for r in judged) / len(judged)
    s["suites"] = {}
    for suite in SUITE_ORDER:
        ks = [k for k in shared if k[0] == suite]
        if ks:
            s["suites"][suite] = {
                **rate_summary(sum(recs[k]["success"] for k in ks), len(ks)),
                "baseline_rate_same_episodes": sum(ref[k]["success"] for k in ks) / len(ks),
            }
    return s


def report(out: Path, reference: Path) -> dict:
    ref = {_key(r): r for r in load_records(reference)}
    summary = {}
    print(
        f"{'condition':12s} {'success':>8s} {'95% CI':>15s} {'n':>4s} {'baseline':>9s}"
        f"   improved / worsened vs baseline (paired)"
    )
    paths = sorted(out.glob("*/episodes.jsonl"), key=lambda p: p.stat().st_mtime)
    for path in paths:
        name = path.parent.name
        s = summarize_condition({_key(r): r for r in load_records(path)}, ref)
        summary[name] = s

        pc = s["vs_baseline"]
        lo, hi = s["ci95"]
        line = (
            f"{name:12s} {100 * s['rate']:8.1f} [{100 * lo:5.1f}, {100 * hi:5.1f}] {s['n']:4d} "
            f"{100 * s['baseline_rate_same_episodes']:9.1f}   "
            f"{pc['only_b']} / {pc['only_a']} (p={pc['p_value']:.3f})"
        )
        if name.startswith("check"):
            line += f"   same outcome {s['same_outcome']}/{s['n']}, same steps {s['same_steps']}/{s['n']}"
        print(line)
        per_suite = "  ".join(
            f"{suite.removeprefix('libero_')} {100 * v['rate']:.0f} (base {100 * v['baseline_rate_same_episodes']:.0f})"
            for suite, v in s["suites"].items()
        )
        print(f"{'':12s} {per_suite}")
        if "instruction_followed" in s:
            f = s["instruction_followed"]
            print(
                f"{'':12s} did the instructed task instead: {f['successes']}/{f['n']}, "
                f"did the original task anyway: {100 * s['original_task_done_when_judged']:.0f}%"
            )
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="*", default=None, choices=list(GROUPS))
    ap.add_argument("--adhoc", nargs="*", default=[], help="NAME:key=value,... (see module doc)")
    ap.add_argument("--suites", nargs="+", default=SUITE_ORDER)
    ap.add_argument("--tasks", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--n-episodes", type=int, default=5, help="init states 0..n-1 per task")
    ap.add_argument("--reference", default=str(REFERENCE))
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    adhoc = dict(parse_adhoc(spec) for spec in args.adhoc)
    groups = (
        args.groups if args.groups is not None else ([] if adhoc else ["check", "seed", "flow"])
    )
    todo = {name: cond for group in groups for name, cond in GROUPS[group].items()} | adhoc

    out = ROOT / "results" / "exp"
    if not args.report_only:
        for name, cond in todo.items():
            run_condition(name, cond, args, out)
    report(out, Path(args.reference))


if __name__ == "__main__":
    main()
