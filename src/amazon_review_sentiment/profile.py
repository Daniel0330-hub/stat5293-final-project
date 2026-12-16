"""Disk-backed full-population aggregates. DuckDB approx_count_distinct uses HLL."""

import json
from pathlib import Path

import duckdb

from .config import CFG


def profile():
    db = duckdb.connect()
    db.execute(
        "SET threads=3; SET memory_limit='2400MB'; SET temp_directory='data/spill'"
    )
    db.execute(f"""create view reviews as select *, product_category as cat,
    case when bucket<{CFG["train_end"]} then 'train' when bucket<{CFG["validation_end"]} then 'valid' else 'test' end as part,
    case when star_rating<3 then 'negative' when star_rating=3 then 'neutral' else 'positive' end as label
    from read_parquet('data/parts/*/*.parquet',hive_partitioning=true)""")

    def save(name, query):
        df = db.sql(query).df()
        print(name, df.head(6).to_string(index=False), flush=True)
        df.to_csv("reports/" + name + ".csv", index=False)
        return df

    a = save(
        "audit",
        """select cat product_category,count(*) reviews,
    countif(star_rating=1) as "1",countif(star_rating=2) as "2",countif(star_rating=3) as "3",countif(star_rating=4) as "4",countif(star_rating=5) as "5",
    count(*)-count(distinct digest) duplicate_text, approx_count_distinct(customer_id) customers,approx_count_distinct(product_id) products,avg(star_rating) mean_stars
    from reviews group by cat order by cat""",
    )
    assert dict(zip(a.product_category, a.reviews)) == json.loads(
        Path("data/counts.json").read_text()
    )
    save(
        "quality",
        """select cat product_category,count(*) n,count(distinct review_id) ids,
    quantile_disc(body_length,[0.25,0.5,0.75,0.95])::varchar lens,sum(helpful_votes)::bigint helpful,sum(total_votes)::bigint votes,
    countif(trim(review_body)='') blanks,countif(trim(review_headline)='') blank_headline,countif(trim(text)='') empty_text,
    countif(star_rating not between 1 and 5) invalid,countif(review_date is null) missing_date,min(review_date) first_day,max(review_date) last_day
    from reviews group by cat order by cat""",
    )
    assert (
        db.sql("select count(distinct review_id) from reviews").fetchall()[0][0]
        == 7391136
    )
    save(
        "verified",
        """select cat product_category,verified_purchase,count(*) n,avg(star_rating) rating,countif(star_rating>=4) pos from reviews group by all order by 1,2""",
    )
    save(
        "activity",
        " union all ".join(
            f"""select cat product_category,'{k}' kind,count(*) entities,countif(n=1) singles,max(n) peak from (select cat,{k}_id,count(*) n from reviews group by all) group by cat"""
            for k in ["customer", "product"]
        )
        + " order by 1,2",
    )
    for name, key, col in [
        ("yearly", "year(review_date)", "cat"),
        ("lengths", "least(5,body_length//100)", "cat"),
        ("coverage", "cat", "part"),
        ("split", "part", "label"),
    ]:
        df = (
            db.sql(f"select {key} as k,{col},count(*) n from reviews group by all")
            .df()
            .pivot(index="k", columns=col, values="n")
            .fillna(0)
            .astype(int)
        )
        df.index.name = {"coverage": "category", "split": "split"}.get(name, "b")
        print(name, df.tail(), flush=True)
        df.to_csv(f"reports/{name}.csv")


if __name__ == "__main__":
    profile()
