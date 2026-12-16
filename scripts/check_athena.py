"""Optionally repeat the five-category audit under the AWS Learner Lab role."""

import os
from pathlib import Path

import awswrangler as wr
import boto3
import pandas as pd

database, table = Path("reports/table.txt").read_text().strip().split(".")
query = (
    Path("appendix/athena.sql").read_text().strip().rstrip(";").split(";")[-1].strip()
)
assert "FROM " + table in query
result = wr.athena.read_sql_query(
    query,
    database=database,
    ctas_approach=False,
    boto3_session=boto3.Session(region_name="us-east-1"),
    s3_output=os.environ["ATHENA_OUTPUT"],
)
expected = pd.read_csv("reports/athena/five_counts.csv")
pd.testing.assert_frame_equal(result, expected, check_dtype=False)
print(result.to_string(index=False))
