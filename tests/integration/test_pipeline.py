import pandas as pd

from amazon_review_sentiment.eda import audit
from amazon_review_sentiment.train import models


def test_chunks_and_models():
    rows = [
        [
            "A",
            str(i),
            str(i),
            str(i % 10),
            "2013-01-01",
            str(i % 5 + 1),
            "",
            ["bad", "poor", "average", "good", "great"][i % 5]
            + " item feature"
            + str(i % 35)
            + " "
            + str(i),
        ]
        for i in range(600)
    ]
    df = pd.DataFrame(
        rows,
        columns=[
            "product_category",
            "review_id",
            "customer_id",
            "product_id",
            "review_date",
            "star_rating",
            "review_headline",
            "review_body",
        ],
    )
    stats, _, _, d = audit([df, df[:2]])
    assert stats.loc["A", "duplicate_id"] == 2
    assert d.text.is_unique
    for _, model in models():
        a = d[d.split == "train"]
        t = d[d.split == "test"]
        assert len(model.fit(a.text, a.y).predict(t.text)) == len(t) > 0
        import numpy as np

        proba = model.predict_proba(t.text)
        assert proba.shape == (len(t), 3)
        assert np.allclose(proba.sum(axis=1), 1, atol=1e-5)
