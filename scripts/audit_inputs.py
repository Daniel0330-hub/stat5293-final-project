"""Reconcile the raw input manifest, all Parquet blocks and the training cache."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import load_npz

from amazon_review_sentiment.config import CFG
from amazon_review_sentiment.prepare import CATS

raw = Path(os.getenv("RAW_DIR", "data/raw"))
for row in Path("configs/sha256.txt").read_text().splitlines():
    checksum, filename = row.split()
    with (raw / filename).open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == checksum, filename
    print("Verified", filename, flush=True)

paths = sorted(Path("data/parts").glob("*/*.parquet"))
assert len(paths) == len(list(Path("data/cache").glob("*.npz")))
counts = np.zeros((len(CATS), 3), dtype=np.int64)
idf = np.load("models/idf.npy")
df = np.zeros_like(idf, dtype=np.int64)
for i, path in enumerate(paths):
    block = pq.ParquetFile(path).read(columns=["digest", "star_rating"])
    x = load_npz(f"data/cache/{i:04d}.npz")
    b, y, g = np.load(f"data/cache/{i:04d}.npy").T
    cat = CATS.index(path.parent.name.split("=")[1])
    assert len(b) == len(block) == x.shape[0] and np.all(g == cat)
    assert np.array_equal(
        y, np.array([0, 0, 1, 2, 2])[block["star_rating"].to_numpy() - 1]
    )
    hashed = np.frombuffer(block["digest"].combine_chunks().buffers()[1], dtype=">u8")
    assert np.array_equal(b, hashed % 100)
    splits = np.digitize(b, [CFG["train_end"], CFG["validation_end"]])
    counts[cat] += np.bincount(splits, minlength=3)
    assert x.has_canonical_format
    df += np.bincount(x[splits == 0].indices, minlength=len(idf))
expected = pd.read_csv("reports/coverage.csv", index_col=0).loc[
    CATS, ["train", "valid", "test"]
]
np.testing.assert_array_equal(expected.values, counts)
np.testing.assert_allclose(
    idf, np.log((counts[:, 0].sum() + 1) / (df + 1)) + 1, rtol=1e-6
)
print("Reconciled", counts.sum(), "records and", len(df), "IDF weights")
