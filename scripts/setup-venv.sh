#!/usr/bin/env bash
# Builds .venv on Windows (Git Bash). See docs/GUIDE.md 0.3 and docs/TROUBLESHOOTING.md T1.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
[ -d .venv ] || py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -q --upgrade pip uv==0.14.0
# uv installs everything from uv.lock except rocm-sdk-core, whose wheel has a console-script name
# ("amdclang++") that uv rejects as invalid; pip accepts it, so pip installs that one wheel, same version.
# --inexact stops uv from removing that pip-installed package on later syncs.
.venv/Scripts/uv sync --frozen --inexact --group dev --no-install-package rocm-sdk-core
.venv/Scripts/python -m pip install -q --no-deps \
  --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm-sdk-core==10.2.0"
.venv/Scripts/python scripts/check_gpu.py
