SELECT product_category,verified_purchase,count(*) n,
 round(avg(star_rating),4) rating,count_if(star_rating>=4) pos
FROM TBL GROUP BY 1,2
