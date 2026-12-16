"""Compare against the four-category submission at 817e0d5."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from amazon_review_sentiment.config import CFG
from amazon_review_sentiment.prepare import CATS

meta = np.vstack([np.load(p) for p in sorted(Path("data/cache").glob("*.npy"))])
bucket, y, category = meta.T
test = bucket >= CFG["validation_end"]
prior = pd.read_csv("reports/prior_groups.csv", index_col=0)
best = Path("reports/selected.txt").read_text().strip()
pred = np.load("data/final.npz")[best]
rows = []
for cat in [*prior.index, "Original four pooled"]:
    mask = test & (
        category != CATS.index("PC")
        if cat not in prior.index
        else category == CATS.index(cat)
    )
    old = prior.loc[cat, "macro"] if cat in prior.index else 0.7317226822151727
    assert mask.sum() == (prior.loc[cat, "n"] if cat in prior.index else 69961)
    new = f1_score(y[mask], pred[mask], average="macro")
    rows.append([cat, mask.sum(), old, new, new - old])
pd.DataFrame(
    rows, columns=["category", "test_n", "prior_macro", "updated_macro", "change"]
).to_csv("reports/comparison.csv", index=False)
