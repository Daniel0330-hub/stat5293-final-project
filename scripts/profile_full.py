from pathlib import Path

from amazon_review_sentiment.cloud import query


def profile(table):
    assert table.replace("_", "").isalnum()
    for file in sorted(Path("sql").glob("*.sql")):
        df = query(file.read_text().replace("TBL", table))
        if file.stem in ("yearly", "lengths"):
            df = (
                df.pivot(index="b", columns="cat", values="n")
                .fillna(0)
                .astype(int)
                .reset_index()
            )
        df.to_csv("reports/" + file.stem + ".csv", index=False)
        print(df)


if __name__ == "__main__":
    profile(Path("reports/table.txt").read_text().strip())
