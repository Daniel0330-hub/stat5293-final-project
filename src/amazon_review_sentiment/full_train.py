"""Five-category training. Keep sparse features in disk shards."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.sparse import load_npz
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.preprocessing import normalize

from .config import CFG
from .prepare import CATS

LABELS = ["negative", "neutral", "positive"]


def weight(x, idf):
    if CFG["tfidf"]["sublinear_tf"]:
        x.data = np.log(x.data) + 1
    x.data *= idf[x.indices]
    return normalize(x, copy=False)


def train():
    rng = np.random.default_rng(CFG["seed"])
    files = sorted(Path("data/cache").glob("*.npz"))
    data = np.vstack([np.load(f.with_suffix(".npy")) for f in files])
    assert len(data) == 7391136
    b, y, g = data.T
    tr = b < CFG["train_end"]
    n = np.bincount(y[tr])
    cw = dict(enumerate(n.sum() / (3 * n)))
    idf = np.load("models/idf.npy")
    svd = TruncatedSVD(
        n_components=CFG["svd_dimensions"], n_iter=4, random_state=CFG["seed"]
    )
    svd.fit(weight(load_npz("data/basis.npz"), idf))
    print("SVD ready", svd.explained_variance_ratio_.sum(), flush=True)
    joblib.dump(svd, "models/svd.joblib")
    dense = np.lib.format.open_memmap(
        "data/dense.npy",
        mode="w+",
        shape=(len(y), CFG["svd_dimensions"]),
        dtype="float32",
    )
    base = {
        "MNB": MultinomialNB(alpha=CFG["bayes_alpha"]),
        "Complement NB": ComplementNB(alpha=CFG["bayes_alpha"]),
    }
    log = SGDClassifier(
        loss="log_loss",
        alpha=1e-6,
        class_weight=cw,
        average=True,
        random_state=CFG["seed"],
    )
    start = np.cumsum([0] + [len(np.load(f.with_suffix(".npy"))) for f in files])
    for epoch in range(3):
        for j, i in enumerate(rng.permutation(len(files))):
            sl = slice(start[i], start[i + 1])
            x = weight(load_npz(files[i]), idf)
            if epoch == 0:
                dense[sl] = svd.transform(x)
            m = tr[sl]
            a = x[m]
            target = y[sl][m]
            if epoch == 0:
                for clf in base.values():
                    clf.partial_fit(a, target, classes=np.arange(3))
            log.partial_fit(a, target, classes=np.arange(3))
            if j % 80 == 0:
                print("epoch", epoch, j, flush=True)
    base["Logistic SGD"] = log
    dense.flush()
    pred = {"Majority": np.full(len(y), n.argmax(), dtype="uint8")}
    for k, model in base.items():
        pred[k] = np.zeros(len(y), dtype="uint8")
        joblib.dump(model, "models/" + k + ".joblib")
    for i, f in enumerate(files):
        sl = slice(start[i], start[i + 1])
        m = ~tr[sl]
        x = weight(load_npz(f)[m], idf)
        for k, model in base.items():
            pred[k][sl][m] = model.predict(x)
    np.savez("data/linear.npz", **pred)
    print("linear models ready", flush=True)
    boost = LGBMClassifier(**CFG["lightgbm"], random_state=CFG["seed"])
    boost.fit(dense[tr], y[tr])
    joblib.dump(boost, "models/LightGBM.joblib")
    pred["LightGBM"] = np.zeros(len(y), dtype="uint8")
    pred["LightGBM"][~tr] = boost.predict(dense[~tr])
    np.savez("data/pred.npz", **pred)


def evaluate(data, pred):
    b, y, g = data.T
    va = (b >= CFG["train_end"]) & (b < CFG["validation_end"])
    te = b >= CFG["validation_end"]
    val = {k: f1_score(y[va], p[va], average="macro") for k, p in pred.items()}
    best = max(val, key=val.get)
    print("Selected", best, val)
    scores = []
    for k, p in pred.items():
        scores.append(
            [
                k,
                val[k],
                accuracy_score(y[te], p[te]),
                f1_score(y[te], p[te], average="macro"),
                f1_score(y[te], p[te], average="weighted"),
            ]
        )
    p = pred[best]
    result = pd.DataFrame(
        scores, columns=["model", "validation_macro", "accuracy", "macro", "weighted"]
    )
    print(result)
    result.to_csv("reports/scores.csv", index=False)
    pd.DataFrame(confusion_matrix(y[te], p[te]), index=LABELS, columns=LABELS).to_csv(
        "reports/matrix.csv"
    )
    pd.DataFrame(
        classification_report(y[te], p[te], target_names=LABELS, output_dict=True)
    ).T.iloc[:3].to_csv("reports/classes.csv")
    rows = []
    for i, cat in enumerate(CATS):
        m = te & (g == i)
        rows.append(
            [
                cat,
                m.sum(),
                f1_score(y[m], p[m], average="macro"),
                accuracy_score(y[m], p[m]),
            ]
        )
    pd.DataFrame(rows, columns=["category", "n", "macro", "accuracy"]).to_csv(
        "reports/groups.csv", index=False
    )
    Path("reports/selected.txt").write_text(best + "\n")


if __name__ == "__main__":
    train()
