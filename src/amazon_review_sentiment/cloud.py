import csv
import os
from pathlib import Path

import awswrangler as wr
import boto3
import pandas as pd

DB = "dsoaws"
BASE = os.environ["REVIEW_BUCKET"].rstrip("/") + "/"
OUT = BASE + "athena-results/"
SOURCE = "amazon_reviews_tsv"
CATS = Path("configs/categories.txt").read_text().splitlines()
FIELDS = [
    "marketplace",
    "customer_id",
    "review_id",
    "product_id",
    "product_parent",
    "product_title",
    "product_category",
    "star_rating",
    "helpful_votes",
    "total_votes",
    "vine",
    "verified_purchase",
    "review_headline",
    "review_body",
    "review_date",
]
session = boto3.Session(region_name="us-east-1")
os.environ["AWS_DEFAULT_REGION"] = "us-east-1"


def query(sql, **kw):
    return wr.athena.read_sql_query(
        sql,
        database=DB,
        boto3_session=session,
        ctas_approach=False,
        s3_output=OUT,
        **kw,
    )


def inventory(table):
    assert table.replace("_", "").isalnum()
    frame = query(f"SELECT product_category, count(*) AS n FROM {table} GROUP BY 1")
    return dict(zip(frame.product_category, frame.n.astype(int)))


def build(folder):
    import uuid

    source = inventory(SOURCE)
    expected = {k: int(source[k]) for k in CATS if k in source}
    missing = set(CATS) - set(expected)
    assert not missing - set(CATS[:2]), source
    files = {cat: folder / f"amazon_reviews_us_{cat}_v1_00.tsv" for cat in missing}
    for path in files.values():
        if not path.exists():
            raise FileNotFoundError(path)
    table = "stat5293_reviews_" + uuid.uuid4().hex[:10]
    target = BASE + "final-project/" + table + "/"
    print(table, target, flush=True)

    def save(df):
        df = df[FIELDS].copy()
        for field in ("star_rating", "helpful_votes", "total_votes"):
            df[field] = pd.to_numeric(df[field], errors="coerce").astype("Int32")
        df["review_date"] = pd.to_datetime(df.review_date, errors="coerce")
        df["year"] = df.review_date.dt.year.astype("Int32")
        wr.s3.to_parquet(
            df=df,
            path=target,
            dataset=True,
            partition_cols=["product_category"],
            database=DB,
            table=table,
            mode="append",
            boto3_session=session,
            index=False,
            dtype={
                **{f: "string" for f in FIELDS},
                "star_rating": "int",
                "helpful_votes": "int",
                "total_votes": "int",
                "year": "int",
                "review_date": "date",
            },
        )

    sql = (
        "SELECT "
        + ",".join(FIELDS)
        + " FROM "
        + SOURCE
        + " WHERE product_category IN ("
        + ",".join(repr(x) for x in CATS if x in expected)
        + ")"
    )
    Path("reports/source.sql").write_text(sql)
    for df in query(sql, chunksize=25000):
        save(df)
    for cat, path in files.items():
        expected[cat] = 0
        for df in pd.read_csv(
            path,
            sep="\t",
            quoting=csv.QUOTE_NONE,
            keep_default_na=False,
            dtype=str,
            chunksize=25000,
        ):
            assert set(df.product_category) == {cat}
            expected[cat] += len(df)
            save(df)
    actual = inventory(table)
    assert actual == expected, (actual, expected)
    assert actual[CATS[0]] == 102084 and actual[CATS[1]] == 85981, actual
    Path("reports/table.txt").write_text(table)
    return table
