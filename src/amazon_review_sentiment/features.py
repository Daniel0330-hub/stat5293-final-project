from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import CountVectorizer

from .config import CFG
from .prepare import CATS


def init():
    global vec
    vec = joblib.load("models/vectorizer.joblib")


def convert(i_path):
    i, p = i_path
    data = pq.ParquetFile(p).read(columns=["text", "bucket", "star_rating"])
    X = vec.transform(data["text"].to_pylist())
    b = data["bucket"].to_numpy()
    y = np.digitize(data["star_rating"].to_numpy(), [3, 4]).astype("uint8")
    g = CATS.index(p.parent.name.split("=")[1])
    stem = f"data/cache/{i:04d}"
    save_npz(stem + ".npz", X, compressed=False)
    np.save(stem + ".npy", np.column_stack((b, y, np.full_like(y, g))))
    return np.bincount(X[b < CFG["train_end"]].indices, minlength=X.shape[1]), int(
        (b < CFG["train_end"]).sum()
    )


def run():
    paths = sorted(Path("data/parts").glob("*/*.parquet"))
    assert len(paths) > 0
    sample = []
    for path in paths:
        d = pq.ParquetFile(path).read(columns=["bucket", "text"])
        ix = np.flatnonzero(d["bucket"].to_numpy() < CFG["train_end"])
        sample.extend(d["text"].take(ix[::64]).to_pylist())
    print("vocabulary sample", len(sample), flush=True)
    vec = CountVectorizer(
        ngram_range=tuple(CFG["tfidf"]["ngram_range"]),
        max_features=CFG["tfidf"]["max_features"],
        min_df=CFG["tfidf"]["min_df"],
        dtype=np.float32,
    )
    base = vec.fit_transform(sample)
    del sample
    print("vocab", base.shape, flush=True)
    save_npz("data/basis.npz", base, compressed=False)
    vec = CountVectorizer(
        ngram_range=tuple(CFG["tfidf"]["ngram_range"]),
        vocabulary=vec.vocabulary_,
        dtype=np.float32,
    )
    joblib.dump(vec, "models/vectorizer.joblib")
    df = 0
    total = 0
    with ProcessPoolExecutor(max_workers=5, initializer=init) as pool:
        for i, (freq, n) in enumerate(pool.map(convert, enumerate(paths))):
            df = df + freq
            total += n
            if i % 25 == 0:
                print("block", i, total, flush=True)
    np.save("models/idf.npy", (np.log((1 + total) / (1 + df)) + 1).astype("float32"))
    print("training rows", total)


if __name__ == "__main__":
    run()
