"""Fine-tune SmolVLA on LIBERO with the recipe of the public checkpoint (lerobot/smolvla_libero).

uv run python scripts/finetune_libero.py --smoke      # 20 steps: checks data, training, saving
uv run python scripts/finetune_libero.py              # full run: 25,000 steps, batch 32
uv run python scripts/finetune_libero.py --resume     # continue from the latest checkpoint

The recipe is read off that checkpoint's train_config.json: start from lerobot/smolvla_base,
train the whole model (VLM and vision encoder unfrozen), AdamW lr 1e-4 with cosine decay over
25,000 steps, batch 32, dataset lerobot/libero. That file cannot be passed to LeRobot 0.6.1 as
is (it has fields this version rejects), so the settings are spelled out here.

Checkpoints go to outputs/train/<name>/checkpoints/<step>/pretrained_model. Evaluate one with
    uv run python scripts/eval_baseline.py --model <that folder> --n-action-steps 10 \
        --n-episodes 20 --tag <name>_nact10
If batch 32 runs out of memory, pass --batch-size 16 (and say so when reporting the result:
it is then no longer the same recipe).
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RENAME_MAP = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}


def latest_checkpoint(output_dir: Path) -> Path:
    steps = [p for p in (output_dir / "checkpoints").glob("*") if p.is_dir() and p.name.isdigit()]
    if not steps:
        raise SystemExit(f"no checkpoints in {output_dir / 'checkpoints'}")
    return max(steps, key=lambda p: int(p.name))


def tolerate_missing_symlink_privilege() -> None:
    """LeRobot marks the newest checkpoint with a `last` symlink. Windows refuses symlinks
    without Developer Mode or admin rights, which would crash training right after the first
    save. Fall back to a text marker; resuming here uses the numbered folder anyway."""
    from lerobot.common import train_utils
    from lerobot.scripts import lerobot_train

    original = train_utils.update_last_checkpoint

    def update_last_checkpoint(checkpoint_dir: Path):
        try:
            return original(checkpoint_dir)
        except OSError as e:
            (checkpoint_dir.parent / "last.txt").write_text(checkpoint_dir.name)
            print(f"[finetune] no symlink privilege ({e.__class__.__name__}); wrote last.txt")
            return checkpoint_dir

    train_utils.update_last_checkpoint = update_last_checkpoint
    if hasattr(lerobot_train, "update_last_checkpoint"):
        lerobot_train.update_last_checkpoint = update_last_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="smolvla_libero_repro")
    ap.add_argument("--steps", type=int, default=25_000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--save-freq", type=int, default=5_000)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="20 steps at batch 4 into <name>_smoke")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.name, args.steps, args.batch_size, args.save_freq = f"{args.name}_smoke", 20, 4, 10
    output_dir = ROOT / "outputs" / "train" / args.name

    from huggingface_hub import snapshot_download

    if args.resume:
        config = latest_checkpoint(output_dir) / "pretrained_model" / "train_config.json"
        print(f"[finetune] resuming from {config.parent}")
        argv = [f"--config_path={config}", "--resume=true"]
    else:
        if output_dir.exists():
            raise SystemExit(f"{output_dir} exists. Use --resume, another --name, or delete it.")
        # A hub id would be turned into a Windows path by LeRobot; give it the local folder.
        base = snapshot_download("lerobot/smolvla_base")
        argv = [
            "--policy.type=smolvla",
            f"--policy.pretrained_path={base}",
            "--policy.load_vlm_weights=true",
            "--policy.freeze_vision_encoder=false",
            "--policy.train_expert_only=false",
            "--policy.num_expert_layers=0",
            "--policy.prefix_length=0",
            "--policy.pad_language_to=max_length",
            f"--policy.scheduler_decay_steps={args.steps}",
            "--policy.push_to_hub=false",
            "--dataset.repo_id=lerobot/libero",
            "--dataset.video_backend=pyav",
            f"--rename_map={json.dumps(RENAME_MAP)}",
            f"--steps={args.steps}",
            f"--batch_size={args.batch_size}",
            f"--save_freq={args.save_freq}",
            f"--num_workers={args.num_workers}",
            "--seed=1000",
            "--log_freq=" + ("5" if args.smoke else "200"),
            "--wandb.enable=false",
            f"--output_dir={output_dir}",
            f"--job_name={args.name}",
        ]

    from lerobot.scripts import lerobot_train

    tolerate_missing_symlink_privilege()
    print("[finetune] lerobot-train " + " ".join(argv), flush=True)
    sys.argv = ["lerobot-train", *argv]
    lerobot_train.main()


if __name__ == "__main__":
    main()
