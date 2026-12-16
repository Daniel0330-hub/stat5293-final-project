"""Classify a headline or body after running the pipeline."""

import sys
from pathlib import Path

import joblib
import numpy as np

from .full_train import LABELS, weight
from .preprocess import clean


def predict(text):
    name = Path("reports/selected.txt").read_text().strip()
    if name == "Majority":
        return "positive"
    vec = joblib.load("models/vectorizer.joblib")
    x = weight(vec.transform([clean(text)]), np.load("models/idf.npy"))
    if name == "LightGBM":
        x = joblib.load("models/svd.joblib").transform(x)
    model = joblib.load("models/" + name + ".joblib")
    return LABELS[int(model.predict(x)[0])]


if __name__ == "__main__":
    print(predict(" ".join(sys.argv[1:])))
