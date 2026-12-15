import sys

import joblib

from .preprocess import clean

if __name__ == "__main__":
    print(joblib.load("models/best.joblib").predict([clean(" ".join(sys.argv[1:]))])[0])
