from amazon_review_sentiment.preprocess import clean, label
from amazon_review_sentiment.sample import bucket


def test_labels():
    assert list(map(label, range(1, 6))) == [
        "negative",
        "negative",
        "neutral",
        "positive",
        "positive",
    ]


def test_markup():
    assert clean(" Nice<br /> &amp; EASY ") == "nice & easy"


def test_hash():
    assert 0 <= bucket("same") < 100 and bucket("same") == bucket("same")


def test_no_negation_loss():
    assert clean("This is NOT good!") == "this is not good!"


def test_every_bucket_is_used():
    from amazon_review_sentiment.sample import partition

    assert {partition(str(i)) for i in range(1000)} == {"train", "valid", "test"}
