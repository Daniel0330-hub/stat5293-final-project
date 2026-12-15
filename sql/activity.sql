SELECT product_category,kind,count(*) entities,count_if(n=1) singles,max(n) peak
FROM (SELECT product_category,kind,id,count(*) n FROM TBL
 CROSS JOIN UNNEST(ARRAY['customer','product'], ARRAY[customer_id,product_id]) AS z(kind,id)
 GROUP BY 1,2,3) GROUP BY 1,2
