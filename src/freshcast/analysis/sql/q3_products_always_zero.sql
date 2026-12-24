-- Q3: products whose discount is 0 in EVERY train row, in every store (train).
-- Tests whether the 865 vs 863 product gap (card vs paper) lines up with these products.
with per_product as (
    select product_id,
           bool_and(discount_status = 'zero') as always_zero,
           bool_or(discount_status = 'zero') as any_zero,
           count(distinct store_id) as n_stores,
           count(distinct series_id) as n_series,
           avg(sale_amount) as mean_daily_sale,
           min(first_category_id) as first_category_id
    from ana_daily
    group by product_id
)
select
    (select count(*) from per_product) as n_products,
    (select count(*) from per_product where always_zero) as products_always_zero,
    (select count(*) from per_product where any_zero and not always_zero) as products_sometimes_zero,
    (select count(*) from per_product where not any_zero) as products_never_zero,
    (select list(product_id order by product_id) from per_product where always_zero)
        as always_zero_product_ids,
    (select sum(n_series) from per_product where always_zero) as always_zero_series,
    (select avg(mean_daily_sale) from per_product where always_zero) as always_zero_mean_daily_sale,
    (select list(distinct first_category_id) from per_product where always_zero)
        as always_zero_categories
