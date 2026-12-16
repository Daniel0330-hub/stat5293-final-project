import numpy as np
import pyarrow.parquet as pq
import pytest
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.naive_bayes import MultinomialNB

from amazon_review_sentiment.full_train import weight
from amazon_review_sentiment.prepare import write_block
from amazon_review_sentiment.sample import bucket


def test_block(tmp_path):
    path = tmp_path / "test.tsv"
    row = [
        "US",
        "1",
        "r",
        "p",
        "2",
        "device",
        "PC",
        "4",
        "0",
        "0",
        "N",
        "Y",
        "Good<br>",
        "",
        "2015-01-01",
    ]
    path.write_text("\t".join(row) + "\n")
    out = tmp_path / "test.parquet"
    write_block((path, 0, path.stat().st_size, "PC", out))
    result = pq.read_table(out).to_pylist()[0]
    assert result["bucket"] == bucket("good")
    assert result["body_length"] == 0 and result["star_rating"] == 4
    assert result["text"] == "good"
    with pytest.raises(AssertionError):
        write_block((path, 0, path.stat().st_size, "Gift Card", out))


def test_features_and_probabilities():
    x = CountVectorizer(dtype=np.float32).fit_transform(
        ["awful bad bad", "okay", "very good", "bad", "good"]
    )
    tf = TfidfTransformer(sublinear_tf=True).fit(x[:3])
    actual = weight(x.copy(), tf.idf_)
    np.testing.assert_allclose(actual.toarray(), tf.transform(x).toarray(), atol=1e-6)
    model = MultinomialNB(alpha=0.3).partial_fit(
        actual[:3], [0, 1, 2], classes=[0, 1, 2]
    )
    np.testing.assert_allclose(model.predict_proba(actual[3:]).sum(axis=1), 1)
    assert model.predict(actual[3:]).tolist() == [0, 2]
