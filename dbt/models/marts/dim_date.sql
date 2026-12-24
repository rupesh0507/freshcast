-- One row per calendar date present in the data (both splits).
-- holiday_flag is reported as-is; whether it is constant per date is a column, not an assumption.
select
    dt,
    min(split) as split,
    count(distinct split) as n_splits,
    isodow(dt) as iso_dow,
    dayname(dt) as day_name,
    isodow(dt) in (6, 7) as is_weekend,
    min(holiday_flag) as holiday_flag_min,
    max(holiday_flag) as holiday_flag_max,
    min(holiday_flag) = max(holiday_flag) as holiday_flag_consistent,
    avg(holiday_flag) as holiday_flag_share
from {{ ref('stg_daily') }}
group by dt
order by dt
