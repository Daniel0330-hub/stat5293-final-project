#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export RAW_DIR="${RAW_DIR:-data/raw}"
if [[ -e data/parts || -e data/cache ]]; then
    echo "Use a clean checkout to avoid mixing partitions from different runs." >&2
    exit 1
fi
uv sync --locked
.venv/bin/python - <<'PY'
import os,hashlib
from pathlib import Path
with (Path(os.environ["RAW_DIR"])/'amazon_reviews_us_PC_v1_00.tsv').open('rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest()=='7a741f79a54aeef2b1f3f60b8095b0a578cc7b670517afc7ab858195eca2a601'
PY
mkdir -p models data/cache reports
for step in prepare profile features full_train logistic; do
    .venv/bin/python -m "amazon_review_sentiment.$step"
    if [[ "$step" == features ]]; then .venv/bin/python scripts/audit_inputs.py; fi
done
.venv/bin/python scripts/compare.py
.venv/bin/python -m amazon_review_sentiment.report
.venv/bin/python scripts/overview.py
.venv/bin/python -m pytest -q
