SELECT product_category, year(review_date) AS review_year, count(*) review_count,
 avg(star_rating) avg_rating, 100.0*count_if(star_rating>=4)/count(*) positive_percentage
FROM TBL GROUP BY 1,2 ORDER BY 1,2
