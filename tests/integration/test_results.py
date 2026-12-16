from pathlib import Path

import numpy as np
import pandas as pd

from amazon_review_sentiment.prepare import CATS


def read(name):
    return pd.read_csv(f"reports/{name}.csv", index_col=0).sort_index()


def test_cloud_and_local():
    cloud = read("athena/five_counts")
    local = read("audit")
    assert len(cloud) == 5 and set(cloud.index) == set(CATS)
    assert cloud.reviews.sum() == 7391136 and cloud.loc["PC", "reviews"] == 6908554
    np.testing.assert_array_equal(cloud[local.columns[:6]], local.iloc[:, :6])
    assert (cloud.ids == cloud.reviews).all()
    assert (cloud.ids == read("quality").ids).all()


def test_quality():
    q = read("quality")
    assert q.blanks.sum() == 193 and q.blank_headline.sum() == 6
    assert q[["invalid", "missing_date", "empty_text"]].values.sum() == 0
    assert (q.n == read("verified").groupby(level=0).n.sum()).all()
    for table in ["yearly", "lengths"]:
        assert (read(table).sum() == q.n).all()


def test_partitions():
    c = read("coverage")
    assert (c > 0).all().all()
    assert (c.sum(axis=1) == read("audit").reviews).all()
    assert (c.sum() == read("split").sum(axis=1)).all()
    assert (c.test == read("groups").n).all()
    stars = read("audit").sum()
    np.testing.assert_array_equal(
        read("split").sum(),
        [stars["1"] + stars["2"], stars["3"], stars["4"] + stars["5"]],
    )


def test_selection_and_predictions():
    scores = read("scores")
    assert len(scores) == 6 and np.isfinite(scores.values).all()
    winner = scores.validation_macro.idxmax()
    assert winner == Path("reports/selected.txt").read_text().strip()
    s = scores.loc[winner]
    cm = read("matrix").values
    support = cm.sum(axis=1)
    np.testing.assert_array_equal(support, read("split").loc["test"])
    f1 = 2 * cm.diagonal() / (support + cm.sum(axis=0))
    np.testing.assert_allclose(f1, read("classes")["f1-score"])
    group = read("groups")
    np.testing.assert_allclose(
        [
            f1.mean(),
            np.average(f1, weights=support),
            cm.trace() / cm.sum(),
            np.average(group.accuracy, weights=group.n),
        ],
        [s.macro, s.weighted, s.accuracy, s.accuracy],
    )


def test_prior_categories():
    frame = read("comparison")
    prior = read("prior_groups")
    matched = frame.loc[prior.index]
    np.testing.assert_array_equal(matched.test_n, prior.n)
    np.testing.assert_allclose(
        matched.updated_macro, read("groups").loc[prior.index, "macro"]
    )
    np.testing.assert_allclose(frame.change, frame.updated_macro - frame.prior_macro)
    assert frame.loc["Original four pooled", "test_n"] == prior.n.sum() == 69961
