-- Reference DDL for a fresh Learner Lab. Substitute the two S3 locations first.
-- The completed run reused the existing TSV table and used cloud.py for Parquet.
-- Run these statements separately in Athena. Use an empty prefix for CTAS.
CREATE DATABASE IF NOT EXISTS dsoaws;

CREATE EXTERNAL TABLE IF NOT EXISTS dsoaws.amazon_reviews_tsv (
 marketplace string, customer_id string, review_id string, product_id string,
 product_parent string, product_title string, product_category string,
 star_rating int, helpful_votes int, total_votes int, vine string,
 verified_purchase string, review_headline string, review_body string,
 review_date string
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY '\t'
LINES TERMINATED BY '\n'
STORED AS TEXTFILE
LOCATION 's3://REPLACE-BUCKET/reviews/tsv/'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE TABLE dsoaws.amazon_reviews_parquet_v2
WITH (format='PARQUET', external_location='s3://REPLACE-BUCKET/reviews/empty-output/',
 partitioned_by=ARRAY['product_category']) AS
SELECT marketplace, customer_id, review_id, product_id, product_parent,
 product_title, star_rating, helpful_votes, total_votes, vine, verified_purchase,
 review_headline, review_body, year(CAST(review_date AS date)) AS "year",
 CAST(review_date AS date) AS review_date, product_category
FROM dsoaws.amazon_reviews_tsv
WHERE product_category IN ('Digital_Software','Digital_Video_Games','Gift Card','Personal_Care_Appliances');

SELECT product_category, count(*) AS reviews, count(DISTINCT review_id) AS review_ids,
 approx_distinct(customer_id) AS customers, approx_distinct(product_id) AS products
FROM dsoaws.amazon_reviews_parquet_v2 GROUP BY 1 ORDER BY 1;
