-- Q6: weather vs stockout rate WITHIN city (stores in one city share weather). Each date gets a
-- within-city tercile of the weather variable from that city's own train dates. Per-city sums
-- for a city bootstrap (18 clusters, so intervals are rough).
with city_day as (
    select city_id, dt, avg($var) as value
    from ana_daily
    group by city_id, dt
),
tercile as (
    select city_id, dt, ntile(3) over (partition by city_id order by value, dt) as t
    from city_day
),
hourly as (
    select h.city_id, t.t, h.is_stockout
    from ana_hour as h
    join tercile as t using (city_id, dt)
    where h.hour in ($hours) and ($exclude_nos = 0 or not h.is_possibly_not_on_sale)
)
select city_id,
       count(*) filter (where t = 3 and is_stockout) as hi_flagged,
       count(*) filter (where t = 3) as hi_n,
       count(*) filter (where t = 1 and is_stockout) as lo_flagged,
       count(*) filter (where t = 1) as lo_n
from hourly
group by city_id
order by city_id
