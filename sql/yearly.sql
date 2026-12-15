SELECT product_category cat, year(review_date) b, count(*) n
FROM TBL GROUP BY 1,2 ORDER BY 1,2
