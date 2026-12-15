#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
uv sync --locked --extra aws
uv run --locked --extra aws python scripts/run.py
uv run --locked --extra aws python scripts/overview.py
uv run --locked --extra aws pytest -q
