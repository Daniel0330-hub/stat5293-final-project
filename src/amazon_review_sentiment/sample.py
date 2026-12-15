from hashlib import blake2b

from .config import CFG


def bucket(key):
    return int.from_bytes(blake2b(key.encode(), digest_size=8).digest(), "big") % 100


def partition(text):
    b = bucket(text)
    return (
        "train"
        if b < CFG["train_end"]
        else "valid"
        if b < CFG["validation_end"]
        else "test"
    )
