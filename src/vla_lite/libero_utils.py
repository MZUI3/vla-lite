"""LIBERO helpers.

Importing ``libero.libero`` for the first time asks for a dataset path through ``input()``,
which hangs scripts and breaks non-interactive runs. ``ensure_libero_config`` writes the
default config up front so the import never prompts.
"""

import importlib.util
import os
from pathlib import Path

import yaml


def libero_config_file() -> Path:
    root = os.environ.get("LIBERO_CONFIG_PATH", os.path.expanduser("~/.libero"))
    return Path(root) / "config.yaml"


def ensure_libero_config() -> Path:
    """Create ``~/.libero/config.yaml`` pointing at the installed package, if missing or stale."""
    config_file = libero_config_file()
    spec = importlib.util.find_spec("libero")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("libero is not installed (run `uv sync`)")
    benchmark_root = Path(next(iter(spec.submodule_search_locations))) / "libero"

    if config_file.exists():
        config = yaml.safe_load(config_file.read_text()) or {}
        # Config written on another machine / venv points at a path that no longer exists.
        if Path(config.get("benchmark_root", "")).exists():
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
