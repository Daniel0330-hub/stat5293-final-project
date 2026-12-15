SELECT marketplace, customer_id, review_id, product_id, product_parent,
       product_title, product_category, star_rating, helpful_votes, total_votes,
       vine, verified_purchase, review_headline, review_body, review_date
FROM dsoaws.amazon_reviews_tsv
WHERE product_category IN ('Digital_Software','Personal_Care_Appliances','Digital_Video_Games','Gift Card')
