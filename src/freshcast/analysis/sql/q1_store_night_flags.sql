-- Q1: do some stores have nearly all series flagged at night? (train)
-- A series is "nearly always flagged at night" when >= $nearly_all of its night hours are flagged.
with per_series as (
    select store_id, series_id, avg(is_stockout::int) as night_flag_rate
    from ana_hour
    where hour in ($night)
    group by store_id, series_id
)
select
    store_id,
    count(*) as n_series,
    avg(night_flag_rate) as mean_night_flag_rate,
    avg((night_flag_rate >= $nearly_all)::int) as share_series_nearly_always_flagged
from per_series
group by store_id
order by store_id
