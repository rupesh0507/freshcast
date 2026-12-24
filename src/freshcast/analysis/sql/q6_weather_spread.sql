-- Q6: does weather vary between stores of the same city on the same date? (train)
with per_city_date as (
    select city_id, dt, count(distinct $var) as n_values
    from ana_daily
    group by city_id, dt
)
select count(*) as city_dates,
       count(*) filter (where n_values > 1) as city_dates_with_store_variation
from per_city_date
