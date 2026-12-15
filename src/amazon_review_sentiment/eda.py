from collections import Counter, defaultdict
from hashlib import sha256

import pandas as pd
from datasketch import HyperLogLogPlusPlus

from .config import CFG
from .preprocess import clean, label
from .sample import partition


def audit(stream, sink=None):
    """Aggregate batches. A disk sink keeps review text out of the full audit state."""
    counts = defaultdict(Counter)
    sketches = defaultdict(
        lambda: [HyperLogLogPlusPlus(p=CFG["hll_precision"]) for _ in range(2)]
    )
    missing = Counter()
    years = Counter()
    ids = set()
    texts = set()
    sample = []
    for df in stream:
        df = df.astype("string").fillna("")
        missing.update({k: int(df[k].str.strip().eq("").sum()) for k in df})
        for row in df.itertuples(index=False):
            cat = row.product_category
            c = counts[cat]
            c["reviews"] += 1
            for h, x in zip(sketches[cat], (row.customer_id, row.product_id)):
                if x:
                    h.update(x.encode())
            years[cat, row.review_date[:4]] += 1
            if row.star_rating not in ["1", "2", "3", "4", "5"]:
                c["invalid"] += 1
                continue
            r = int(row.star_rating)
            c[str(r)] += 1
            text = clean(row.review_headline + " " + row.review_body)
            if not text or not row.review_id:
                c["empty"] += 1
                continue
            if row.review_id in ids:
                c["duplicate_id"] += 1
                continue
            ids.add(row.review_id)
            digest = sha256(text.encode()).digest()
            if digest in texts:
                c["duplicate_text"] += 1
            texts.add(digest)
            sample.append((cat, text, label(r), partition(text)))
        if sink is not None and sample:
            sink(pd.DataFrame(sample, columns=["category", "text", "y", "split"]))
            sample.clear()
    for cat, (a, b) in sketches.items():
        counts[cat].update(customers=round(a.count()), products=round(b.count()))
    return (
        pd.DataFrame(counts).T.fillna(0).astype(int),
        pd.Series(missing),
        pd.Series(years).unstack(0).fillna(0),
        pd.DataFrame(sample, columns=["category", "text", "y", "split"]),
    )
