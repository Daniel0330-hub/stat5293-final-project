import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import make_pipeline

from .config import CFG


def models():
    from lightgbm import LGBMClassifier

    opts = dict(CFG["tfidf"])
    opts["ngram_range"] = tuple(opts["ngram_range"])
    bayes = CFG["bayes_alpha"]
    seed = CFG["seed"]
    for name, clf in [
        ("Majority", DummyClassifier(strategy="most_frequent")),
        ("Complement NB", ComplementNB(alpha=bayes)),
        ("Logistic", LogisticRegression(**CFG["logistic"])),
        ("MNB", MultinomialNB(alpha=bayes)),
        (
            "LightGBM",
            make_pipeline(
                TruncatedSVD(
                    n_components=CFG["svd_dimensions"], n_iter=4, random_state=seed
                ),
                LGBMClassifier(**CFG["lightgbm"], random_state=seed),
            ),
        ),
    ]:
        dtype = np.float32 if name in ("MNB", "LightGBM") else np.float64
        yield name, make_pipeline(TfidfVectorizer(**opts, dtype=dtype), clf)
