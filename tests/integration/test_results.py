from pathlib import Path

import numpy as np
import pandas as pd

from amazon_review_sentiment.eda import audit


def read(name):
    return pd.read_csv(Path("reports") / (name + ".csv"), index_col=0)


def test_complete_population():
    a = read("audit")
    assert a.reviews.to_dict() == dict(
        Digital_Software=102084,
        Digital_Video_Games=145431,
        Personal_Care_Appliances=85981,
        **{"Gift Card": 149086},
    )
    assert a.reviews.sum() == 482582
    for f in ["lengths", "yearly"]:
        assert read(f).sum().to_dict() == a.reviews.to_dict()
    assert read("quality").ids.to_dict() == a.reviews.to_dict()
    assert read("verified").groupby(level=0).n.sum().to_dict() == a.reviews.to_dict()
    assert read("coverage").sum(axis=1).to_dict() == a.reviews.to_dict()
    assert read("coverage").sum().to_dict() == read("split").sum(axis=1).to_dict()
    assert read("coverage").test.to_dict() == read("groups").n.to_dict()
    assert a[list("12345")].sum(axis=1).equals(a.reviews)
    assert list(read("split").sum()) == [
        a["1"].sum() + a["2"].sum(),
        a["3"].sum(),
        a["4"].sum() + a["5"].sum(),
    ]


def test_reconstruct_scores():
    scores = read("scores")
    assert set(scores.index) == {
        "Majority",
        "Logistic",
        "MNB",
        "Complement NB",
        "LightGBM",
    }
    best = scores.loc[scores.validation_macro.idxmax()]
    matrix = read("matrix")
    assert matrix.sum(axis=1).to_dict() == read("split").loc["test"].to_dict()
    f1 = 2 * np.diag(matrix) / (matrix.sum() + matrix.sum(axis=1))
    assert np.isclose(best.macro, f1.mean())
    assert np.isclose(best.accuracy, np.trace(matrix) / matrix.values.sum())
    assert np.isclose(best.weighted, np.average(f1, weights=matrix.sum(axis=1)))
    assert best.macro > scores.loc["Majority", "macro"]
    assert np.allclose(f1, read("classes")["f1-score"])


def test_roundtrip(tmp_path):
    src = pd.read_csv(
        "tests/fixtures/sample.txt", sep="\t", dtype=str, keep_default_na=False
    )
    dst = tmp_path / "tiny.parquet"
    src.to_parquet(dst, index=False)
    a, m, _, d = audit([pd.read_parquet(dst)])
    assert m["review_body"] == 1 and a.loc["Demo", "duplicate_text"] == 1
    assert len(d) == 3 and d.groupby("text").split.nunique().max() == 1
    assert a.loc["Demo", "invalid"] == 1 and a.loc["Demo", "empty"] == 1


def test_athena_exports_match():
    counts = read("audit")
    stars = (
        read("athena/rating_distribution")
        .reset_index()
        .pivot(index="product_category", columns="star_rating", values="review_count")
    )
    stars.columns = stars.columns.astype(str)
    assert stars.loc[counts.index, list("12345")].equals(counts[list("12345")])
    inventory = read("athena/hyperloglog_statistics").loc[counts.index]
    assert inventory.total_reviews.equals(counts.reviews)
    assert np.allclose(
        (stars @ np.arange(1, 6)) / counts.reviews, inventory.avg_rating, atol=0.00005
    )
    missing = read("athena/missing_data_analysis")
    assert missing.missing_review_body.to_dict() == read("quality").blanks.to_dict()
    assert (
        not missing[
            ["missing_review_headline", "missing_review_date", "missing_star_rating"]
        ]
        .to_numpy()
        .any()
    )
    assert (
        read("athena/duplicate_review_analysis").unique_review_ids.to_dict()
        == counts.reviews.to_dict()
    )
    earlier = (
        read("athena/temporal_trends_analysis").groupby(level=0).review_count.sum()
    )
    assert (counts.reviews - earlier).to_dict() == missing.missing_review_body.to_dict()


def test_verified_and_error_breakdown():
    a = read("audit")
    assert (a["4"] + a["5"]).to_dict() == read("verified").groupby(
        level=0
    ).pos.sum().to_dict()
    m = read("matrix")
    c = read("classes")
    assert np.allclose(np.diag(m) / m.sum(), c.precision)
    assert np.allclose(np.diag(m) / m.sum(axis=1), c.recall)
    assert np.array_equal(m.sum(axis=1), c.support)
    assert (read("scores").accuracy * m.values.sum()).sub(
        (read("scores").accuracy * m.values.sum()).round()
    ).abs().max() < 1e-6


def test_streaming_sink(tmp_path):
    df = pd.read_csv(
        "tests/fixtures/sample.txt", sep="\t", keep_default_na=False, dtype=str
    )

    def write(batch):
        batch.to_parquet(
            tmp_path / f"{len(list(tmp_path.iterdir()))}.parquet", index=False
        )

    stats, _, _, held = audit([df[:1], df[1:]], sink=write)
    assert held.empty and stats.loc["Demo", "reviews"] == 5
    assert len(pd.read_parquet(tmp_path)) == 3
