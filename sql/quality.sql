SELECT product_category, count(*) n, count(distinct review_id) ids,
 approx_percentile(length(review_body),ARRAY[0.25,0.5,0.75,0.95]) lens,
 sum(helpful_votes) helpful, sum(total_votes) votes,
 count_if(trim(coalesce(review_body,''))='') blanks,
 min(review_date) first_day, max(review_date) last_day
FROM TBL GROUP BY 1
