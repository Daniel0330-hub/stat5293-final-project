-- Athena, database dsoaws. Run separately, replacing YOUR-BUCKET.
-- Use new destination table names and an empty Parquet prefix for a fresh build.
CREATE EXTERNAL TABLE IF NOT EXISTS stat5293_pc_tsv_1216 (
 marketplace string, customer_id string, review_id string, product_id string,
 product_parent string, product_title string, product_category string,
 star_rating int, helpful_votes int, total_votes int, vine string,
 verified_purchase string, review_headline string, review_body string, review_date string
) ROW FORMAT DELIMITED FIELDS TERMINATED BY '\t' STORED AS TEXTFILE
LOCATION 's3://YOUR-BUCKET/final-project/pc-20261216/tsv/'
TBLPROPERTIES ('skip.header.line.count'='1');

CREATE TABLE stat5293_five_1216 WITH (
 format='PARQUET', external_location='s3://YOUR-BUCKET/final-project/pc-20261216/parquet/',
 partitioned_by=ARRAY['product_category']) AS
SELECT marketplace, customer_id, review_id, product_id, product_parent, product_title,
 star_rating, helpful_votes, total_votes, vine, verified_purchase, review_headline,
 review_body, cast(review_date as date) review_date, year(cast(review_date as date)) review_year,
 product_category FROM stat5293_pc_tsv_1216 WHERE product_category='PC'
UNION ALL
SELECT marketplace, customer_id, review_id, product_id, product_parent, product_title,
 star_rating, helpful_votes, total_votes, vine, verified_purchase, review_headline,
 review_body, cast(review_date as date), year(cast(review_date as date)), product_category
FROM stat5293_reviews_6c76c55955
WHERE product_category IN ('Digital_Software','Digital_Video_Games','Gift Card','Personal_Care_Appliances');

SELECT product_category, count(*) reviews, count(distinct review_id) ids,
 count_if(star_rating=1) AS "1", count_if(star_rating=2) AS "2",
 count_if(star_rating=3) AS "3", count_if(star_rating=4) AS "4", count_if(star_rating=5) AS "5"
FROM stat5293_five_1216 GROUP BY 1 ORDER BY 1;
