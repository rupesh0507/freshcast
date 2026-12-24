-- Q3: inside series with BOTH zero and non-zero discount days, compare those days (train).
-- Per-series sums for a series-level bootstrap.
with mixed as (
    select series_id from ana_daily group by series_id
    having bool_or(discount_status = 'zero') and bool_or(discount_status <> 'zero')
)
select d.series_id,
       sum(sale_amount) filter (where discount_status = 'zero') as zero_sale,
       count(*) filter (where discount_status = 'zero') as zero_n,
       sum(sale_amount) filter (where discount_status <> 'zero') as other_sale,
       count(*) filter (where discount_status <> 'zero') as other_n,
       sum(activity_flag) filter (where discount_status = 'zero') as zero_activity,
       sum(activity_flag) filter (where discount_status <> 'zero') as other_activity
from ana_daily as d
join mixed using (series_id)
group by d.series_id
order by d.series_id
