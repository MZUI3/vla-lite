# One-shot environment setup for Windows (PowerShell).
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[setup] installing uv"
    powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

Write-Host "[setup] uv sync (Python 3.12 + CUDA 12.8 PyTorch + LeRobot + LIBERO)"
uv sync
if ($LASTEXITCODE -ne 0) { throw "uv sync failed" }

Write-Host "[setup] checking environment"
uv run python scripts/check_env.py
