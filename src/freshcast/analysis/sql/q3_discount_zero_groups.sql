-- Q3: series grouped by how often discount == 0 (train): never / some days / every day.
with s as (
    select series_id, store_id, city_id, first_category_id, product_id,
           count(*) as n_days,
           count(*) filter (where discount_status = 'zero') as zero_days,
           avg(sale_amount) as avg_daily_sale,
           avg(activity_flag) as activity_share,
           avg((sale_amount = 0)::int) as zero_sales_rate,
           sum(stock_hour6_22_cnt) / (count(*) * 16.0) as daytime_stockout_rate
    from ana_daily
    group by series_id, store_id, city_id, first_category_id, product_id
)
select
    case when zero_days = 0 then 'never'
         when zero_days = n_days then 'every_day'
         else 'some_days' end as grp,
    count(*) as n_series,
    count(distinct store_id) as n_stores,
    count(distinct city_id) as n_cities,
    count(distinct first_category_id) as n_categories,
    count(distinct product_id) as n_products,
    sum(zero_days) as zero_days,
    avg(avg_daily_sale) as mean_avg_daily_sale,
    median(avg_daily_sale) as median_avg_daily_sale,
    avg(activity_share) as mean_activity_share,
    avg(zero_sales_rate) as mean_zero_sales_rate,
    avg(daytime_stockout_rate) as mean_daytime_stockout_rate
from s
group by grp
order by grp
