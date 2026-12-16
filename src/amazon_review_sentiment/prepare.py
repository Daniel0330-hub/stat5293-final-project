"""Process fixed-size TSV blocks in parallel. Keep complete, typed Parquet partitions."""

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .preprocess import clean

CATS = Path("configs/categories.txt").read_text().splitlines()
HEADER = "marketplace customer_id review_id product_id product_parent product_title product_category star_rating helpful_votes total_votes vine verified_purchase review_headline review_body review_date".split()


def write_block(args):
    path, start, end, cat, out = args
    with open(path, "rb") as f:
        f.seek(start)
        block = f.read(end - start)
    records = [
        line.rstrip(b"\r").decode().split("\t") for line in block.split(b"\n") if line
    ]
    assert all(len(x) == 15 and x[6] == cat for x in records), (path, start)
    cols = dict(zip(HEADER, zip(*records)))
    clean_text = [clean(x[12] + " " + x[13]) for x in records]
    keys = [hashlib.blake2b(x.encode(), digest_size=8).digest() for x in clean_text]
    cols["digest"] = pa.array(keys, type=pa.binary(8))
    cols["bucket"] = pa.array(
        [int.from_bytes(k, "big") % 100 for k in keys], type=pa.int8()
    )
    cols["text"] = clean_text
    for col in ["star_rating", "helpful_votes", "total_votes"]:
        cols[col] = pa.array(cols[col]).cast(pa.int32())
    cols["review_date"] = pa.array(cols["review_date"]).cast(pa.date32())
    cols["body_length"] = pa.array([len(x[13]) for x in records], type=pa.int32())
    del cols["product_category"]
    pq.write_table(pa.table(cols), out, compression="zstd", compression_level=1)
    return len(records)


def prepare():
    raw = Path(os.environ.get("RAW_DIR", "data/raw"))
    jobs = []
    for cat in CATS:
        path = raw / ("amazon_reviews_us_" + cat.replace(" ", "_") + "_v1_00.tsv")
        folder = Path("data/parts") / ("product_category=" + cat)
        folder.mkdir(exist_ok=True, parents=True)
        with path.open("rb") as f:
            assert f.readline().decode().strip().split("\t") == HEADER
            i = 0
            while f.tell() < path.stat().st_size:
                start = f.tell()
                f.seek(min(path.stat().st_size, start + 12000000))
                f.readline()
                jobs.append((path, start, f.tell(), cat, folder / f"{i:04d}.parquet"))
                i += 1
    counts = {}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for i, n in enumerate(pool.map(write_block, jobs)):
            cat = jobs[i][3]
            counts[cat] = counts.get(cat, 0) + n
            if i % 20 == 0:
                print(i, len(jobs), counts, flush=True)
    print(counts)
    Path("data/counts.json").write_text(json.dumps(counts))


if __name__ == "__main__":
    prepare()
