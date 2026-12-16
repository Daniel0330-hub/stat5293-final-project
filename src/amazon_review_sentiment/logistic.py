"""Refit the original class-balanced multinomial logistic regression."""

from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, load_npz
from sklearn.linear_model import LogisticRegression

from .config import CFG
from .full_train import evaluate, weight


def fit():
    files = sorted(Path("data/cache").glob("*.npz"))
    meta = np.vstack([np.load(f.with_suffix(".npy")) for f in files])
    tr = meta[:, 0] < CFG["train_end"]
    idf = np.load("models/idf.npy")
    pointers = [0]
    size = 0
    with open("data/values.bin", "wb") as v, open("data/indices.bin", "wb") as j:
        for f in files:
            sel = np.load(f.with_suffix(".npy"))[:, 0] < CFG["train_end"]
            x = weight(load_npz(f)[sel], idf)
            x.data.astype("float64").tofile(v)
            x.indices.tofile(j)
            pointers.extend(x.indptr[1:] + size)
            size += x.nnz
    x = csr_matrix(
        (
            np.memmap("data/values.bin", mode="r", dtype="float64"),
            np.memmap("data/indices.bin", mode="r", dtype="int32"),
            np.asarray(pointers, dtype="int32"),
        ),
        shape=(int(tr.sum()), len(idf)),
    )
    del pointers
    print(x.shape, x.nnz, flush=True)
    clf = LogisticRegression(**CFG["logistic"])
    clf.fit(x, meta[tr, 1])
    joblib.dump(clf, "models/Logistic.joblib")
    print("iterations", clf.n_iter_, flush=True)
    pred = dict(np.load("data/pred.npz"))
    allp = []
    for f in files:
        sel = np.load(f.with_suffix(".npy"))[:, 0] >= CFG["train_end"]
        allp.append(clf.predict(weight(load_npz(f)[sel], idf)))
    pred["Logistic"] = np.zeros(len(meta), dtype="uint8")
    pred["Logistic"][~tr] = np.concatenate(allp)
    np.savez("data/final.npz", **pred)
    evaluate(meta, pred)


if __name__ == "__main__":
    fit()
