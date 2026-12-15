import csv
import os
import re
from pathlib import Path

import pandas as pd


def chunks():
    table = os.getenv("ATHENA_TABLE")
    if table:
        import awswrangler as wr

        db, name = table.split(".")
        assert all(re.fullmatch(r"\w+", s) for s in (db, name))
        categories = Path("configs/categories.txt").read_text().splitlines()
        assert all(re.fullmatch(r"[A-Za-z0-9_ ]+", s) for s in categories)
        values = ",".join(repr(s) for s in categories)
        sql = f"SELECT * FROM {name} WHERE product_category IN ({values}) ORDER BY product_category,review_id"
        yield from wr.athena.read_sql_query(
            sql,
            database=db,
            ctas_approach=False,
            chunksize=5000,
            s3_output=os.environ["ATHENA_OUTPUT"],
            keep_files=True,
        )
    else:
        for cat in Path("configs/categories.txt").read_text().splitlines():
            path = (
                Path(os.getenv("RAW_DIR", "data/raw"))
                / f"amazon_reviews_us_{cat}_v1_00.tsv"
            )
            yield from pd.read_csv(
                path,
                sep="\t",
                quoting=csv.QUOTE_NONE,
                dtype=str,
                keep_default_na=False,
                chunksize=5000,
            )
