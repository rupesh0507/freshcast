-- Q3: category mix of series with any discount == 0 day vs all others (train).
with s as (
    select series_id, first_category_id,
           bool_or(discount_status = 'zero') as any_zero
    from ana_daily
    group by series_id, first_category_id
)
select first_category_id,
       count(*) filter (where any_zero) as zero_series,
       count(*) filter (where not any_zero) as other_series
from s
group by first_category_id
order by zero_series desc, other_series desc, first_category_id
