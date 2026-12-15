"""AWS entry point. Set REBUILD_PARQUET=1 only when a fresh dataset is needed."""

import os
from pathlib import Path

from profile_full import profile

from amazon_review_sentiment import cloud
from amazon_review_sentiment.evaluate import run
from amazon_review_sentiment.report import render

for directory in [
    "models",
    "reports/figures",
    "data/raw",
    "data/samples",
    "data/processed",
]:
    Path(directory).mkdir(exist_ok=True, parents=True)
path = Path("reports/table.txt")
if os.getenv("REBUILD_PARQUET") == "1" or not path.exists():
    table = cloud.build(Path(os.getenv("RAW_DIR", "data/raw")))
else:
    table = path.read_text().strip()
counts = cloud.inventory(table)
expected = {
    "Digital_Software": 102084,
    "Digital_Video_Games": 145431,
    "Gift Card": 149086,
    "Personal_Care_Appliances": 85981,
}
if counts != expected:
    raise ValueError(f"Unexpected Parquet inventory: {counts}")
print(counts)
os.environ.update(ATHENA_TABLE="dsoaws." + table, ATHENA_OUTPUT=cloud.OUT)
run()
profile(table)
render()
