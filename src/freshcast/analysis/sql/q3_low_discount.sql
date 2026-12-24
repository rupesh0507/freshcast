-- Q3 add-on: discounts above 0 and below 0.2 (train). Not assumed to be normal discounts.
-- Compares their sales level with normal discounts and the discount = 0 segment, and measures
-- overlap with series that ever have discount = 0.
with tagged as (
    select *,
           case when discount_status = 'zero' then 'zero'
                when discount > 0 and discount < 0.2 then 'low_0_0.2'
                when discount_status = 'ok' then 'normal_0.2_1'
                else discount_status end as band
    from ana_daily
),
zero_series as (
    select distinct series_id from tagged where band = 'zero'
),
low_series as (
    select distinct series_id from tagged where band = 'low_0_0.2'
)
select
    band,
    count(*) as n_rows,
    count(distinct series_id) as n_series,
    count(distinct store_id) as n_stores,
    count(distinct product_id) as n_products,
    count(distinct first_category_id) as n_categories,
    avg(sale_amount) as mean_daily_sale,
    median(sale_amount) as median_daily_sale,
    avg(activity_flag) as activity_share,
    min(discount) as min_discount,
    max(discount) as max_discount,
    count(distinct series_id) filter (where series_id in (select series_id from zero_series))
        as series_also_in_zero_segment,
    count(distinct series_id) filter (where series_id in (select series_id from low_series))
        as series_also_with_low_discount
from tagged
group by band
order by band
