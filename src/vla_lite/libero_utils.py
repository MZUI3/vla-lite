"""LIBERO helpers.

Call ``prepare_libero()`` before importing ``libero`` / ``lerobot.envs.libero``. It works around
problems that otherwise crash or hang the import:

- Importing ``libero.libero`` for the first time asks for a dataset path through ``input()``,
  which hangs scripts. ``ensure_libero_config`` writes the default config up front.
- robosuite 1.4 on Windows (none of these apply on Linux):
  - logs to the hard-coded ``/tmp/robosuite.log`` (``C:\\tmp`` does not exist),
  - loads ``mujoco.dll`` from its own ``utils/`` folder instead of the ``mujoco`` package,
  - forces ``MUJOCO_GL=egl`` because ``MUJOCO_GPU_RENDERING`` defaults to True, and then
    rejects ``egl`` as invalid on Windows.
  The fixes are written into the installed robosuite (``mujoco.dll`` copy and a
  ``macros_private.py`` that robosuite imports first), so they also hold in the worker
  processes that vectorized LeRobot eval spawns. MuJoCo then renders via glfw/WGL on the GPU.
"""

import importlib.util
import os
import platform
import shutil
import sys
from pathlib import Path

import yaml


def _package_dir(name: str) -> Path:
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.submodule_search_locations:
        raise ImportError(f"{name} is not installed (run `uv sync`)")
    return Path(next(iter(spec.submodule_search_locations)))


def libero_config_file() -> Path:
    root = os.environ.get("LIBERO_CONFIG_PATH", os.path.expanduser("~/.libero"))
    return Path(root) / "config.yaml"


def ensure_libero_config() -> Path:
    """Point ``~/.libero/config.yaml`` at the installed package (rewrites configs from other venvs)."""
    config_file = libero_config_file()
    benchmark_root = _package_dir("libero") / "libero"

    if config_file.exists():
        config = yaml.safe_load(config_file.read_text()) or {}
        if config.get("benchmark_root") == str(benchmark_root):
            return config_file

    config = {
        "benchmark_root": str(benchmark_root),
        "bddl_files": str(benchmark_root / "bddl_files"),
        "init_states": str(benchmark_root / "init_files"),
        "datasets": str(benchmark_root.parent / "datasets"),
        "assets": str(benchmark_root / "assets"),
    }
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text(yaml.safe_dump(config))
    return config_file


_ROBOSUITE_MACROS_PRIVATE = """\
# Written by vla_lite.libero_utils: Windows fixes for robosuite 1.4.
import robosuite.macros as _macros

_macros.MUJOCO_GPU_RENDERING = False  # would force MUJOCO_GL=egl, which is Linux-only
_macros.FILE_LOGGING_LEVEL = None  # log file /tmp/robosuite.log cannot be created on Windows
"""


def patch_robosuite_for_windows() -> None:
    """Idempotent; re-applied after `uv sync` reinstalls robosuite."""
    if platform.system() != "Windows":
        return
    robosuite_dir = _package_dir("robosuite")
    dll = robosuite_dir / "utils" / "mujoco.dll"
    if not dll.exists():
        shutil.copy2(_package_dir("mujoco") / "mujoco.dll", dll)
    macros_private = robosuite_dir / "macros_private.py"
    if not macros_private.exists() or macros_private.read_text() != _ROBOSUITE_MACROS_PRIVATE:
        if "robosuite" in sys.modules:
            raise RuntimeError("call prepare_libero() before importing robosuite / libero")
        macros_private.write_text(_ROBOSUITE_MACROS_PRIVATE)


def prepare_libero() -> Path:
    patch_robosuite_for_windows()
    return ensure_libero_config()
