from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from threadpoolctl import threadpool_limits

from .eda import audit
from .ingest import chunks
from .train import models


def run():
    import itertools
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        parts = itertools.count()

        def store(batch):
            batch.to_parquet(Path(tmp) / f"{next(parts):06d}.parquet", index=False)

        stats, missing, years, _ = audit(chunks(), sink=store)
        # Only model inputs are materialized, after completing the streaming audit.
        d = pd.read_parquet(tmp)
    assert set(stats.index) == set(
        Path("configs/categories.txt").read_text().splitlines()
    )
    coverage = pd.crosstab(d.category, d.split)
    assert coverage.sum(axis=1).to_dict() == stats.reviews.to_dict()
    assert len(d) == 482582
    for name, table in [
        ("audit", stats),
        ("missing", missing),
        ("years", years),
        ("split", pd.crosstab(d.split, d.y)),
        ("coverage", coverage),
    ]:
        table.to_csv("reports/" + name + ".csv")
        print(table)
    with threadpool_limits(limits=1, user_api="blas"):
        benchmark(d)


def benchmark(d):
    a, v, t = [d[d.split == s] for s in ("train", "valid", "test")]
    scores = []
    for i, (name, m) in enumerate(models()):
        m.fit(a.text, a.y)
        scores.append([name, f1_score(v.y, m.predict(v.text), average="macro")])
        joblib.dump(m, f"models/candidate{i}.joblib")
        print(scores[-1], flush=True)
        del m
    best = max(range(len(scores)), key=lambda i: scores[i][1])
    for i, row in enumerate(scores):
        model = joblib.load(f"models/candidate{i}.joblib")
        p = model.predict(t.text)
        row.extend(
            [
                accuracy_score(t.y, p),
                f1_score(t.y, p, average="macro"),
                f1_score(t.y, p, average="weighted"),
            ]
        )
        if i == best:
            joblib.dump(model, "models/best.joblib")
            labels = sorted(t.y.unique())
            pd.DataFrame(
                confusion_matrix(t.y, p, labels=labels), index=labels, columns=labels
            ).to_csv("reports/matrix.csv")
            pd.DataFrame(classification_report(t.y, p, output_dict=True)).T.iloc[
                :3
            ].to_csv("reports/classes.csv")
            groups = []
            for cat, g in t.groupby("category"):
                groups.append(
                    [cat, len(g), f1_score(g.y, model.predict(g.text), average="macro")]
                )
            pd.DataFrame(groups, columns=["category", "n", "macro"]).to_csv(
                "reports/groups.csv", index=False
            )
        del model
    result = pd.DataFrame(
        scores, columns=["model", "validation_macro", "accuracy", "macro", "weighted"]
    )
    result.to_csv("reports/scores.csv", index=False)
    print(result)


if __name__ == "__main__":
    run()
