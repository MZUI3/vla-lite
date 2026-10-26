#!/usr/bin/env bash
# One-shot environment setup for Linux / WSL2.
#   bash scripts/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null 2>&1; then
    echo "[setup] installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

echo "[setup] uv sync (Python 3.12 + CUDA 12.8 PyTorch + LeRobot + LIBERO)"
uv sync

echo "[setup] checking environment"
uv run python scripts/check_env.py
