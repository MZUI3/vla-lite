"""Run a LeRobot CLI (eval / train) after applying the LIBERO fixes in vla_lite.libero_utils.

    uv run python scripts/run_lerobot.py eval --policy.path=lerobot/smolvla_libero \
        --env.type=libero --env.task=libero_spatial --rename_map=libero \
        --eval.n_episodes=10 --eval.batch_size=1
    uv run python scripts/run_lerobot.py train --policy.path=lerobot/smolvla_base ...

Arguments after the command name are passed to lerobot-eval / lerobot-train, except:

- A Hub repo id in ``--policy.path`` is downloaded first and replaced by the local snapshot
  path. LeRobot wraps it in ``Path()``, which on Windows turns ``lerobot/x`` into ``lerobot\\x``.
- ``--rename_map=<preset>`` expands to the JSON mapping of that preset (JSON on the command
  line is painful to quote in PowerShell). A literal JSON map is passed through unchanged.
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vla_lite.libero_utils import prepare_libero

COMMANDS = {
    "eval": "lerobot.scripts.lerobot_eval",
    "train": "lerobot.scripts.lerobot_train",
}

RENAME_PRESETS = {
    # LIBERO env / dataset camera keys -> SmolVLA camera slots
    "libero": {
        "observation.images.image": "observation.images.camera1",
        "observation.images.image2": "observation.images.camera2",
    },
}


def rewrite_args(args: list[str]) -> list[str]:
    from huggingface_hub import snapshot_download

    out = []
    for arg in args:
        key, sep, value = arg.partition("=")
        if key == "--policy.path" and sep and not os.path.isdir(value) and value.count("/") == 1:
            value = snapshot_download(value)
            print(f"[run_lerobot] --policy.path resolved to {value}")
            arg = f"{key}={value}"
        elif key == "--rename_map" and value in RENAME_PRESETS:
            arg = f"{key}={json.dumps(RENAME_PRESETS[value])}"
        out.append(arg)
    return out


if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
    sys.exit(f"usage: run_lerobot.py {{{'|'.join(COMMANDS)}}} [lerobot args...]")

prepare_libero()
command = sys.argv[1]
args = rewrite_args(sys.argv[2:])
module = __import__(COMMANDS[command], fromlist=["main"])
sys.argv = [f"lerobot-{command}", *args]
module.main()
