SELECT product_category cat, least(5,cast(floor(length(coalesce(review_body,chr(32)))/100.0) as integer)) b,
 count(*) n FROM TBL GROUP BY 1,2 ORDER BY 1,2
