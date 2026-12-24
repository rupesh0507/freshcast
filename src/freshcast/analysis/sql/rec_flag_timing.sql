-- When does the stockout flag switch on? (train, real data)
-- Sales in the FIRST flagged hour vs LATER flagged hours of daytime-starting episodes, and in
-- the last in-stock hour just before the episode, compared with ordinary in-stock hours.
with ep as (
    select series_id, start_dt as dt, start_hour, n_hours
    from ana_episode
    where not left_censored and start_hour between 6 and 22
),
flagged as (
    select h.sale, h.hour - e.start_hour as pos
    from ep as e
    join ana_hour as h
      on h.series_id = e.series_id and h.dt = e.dt
     and h.hour between e.start_hour and least(e.start_hour + e.n_hours - 1, 22)
),
before as (
    select h.series_id, h.hour, h.sale
    from ep as e
    join ana_hour as h
      on h.series_id = e.series_id and h.dt = e.dt and h.hour = e.start_hour - 1
    where not h.is_stockout
),
cell as (
    select series_id, hour, avg(sale) as mean_sale
    from ana_hour
    where not is_stockout and hour between 5 and 22
    group by series_id, hour
)
select 'first_flagged_hour' as grp, count(*) as n_hours, avg((sale > 0)::int) as share_with_sale,
       avg(sale) as mean_sale, null::double as ratio_to_series_hour_mean
from flagged where pos = 0
union all
select 'later_flagged_hours', count(*), avg((sale > 0)::int), avg(sale), null
from flagged where pos >= 1
union all
select 'last_in_stock_hour_before', count(*), avg((b.sale > 0)::int), avg(b.sale),
       sum(b.sale) / sum(c.mean_sale)
from before as b join cell as c using (series_id, hour)
union all
select 'all_in_stock_hours_5_22', count(*), avg((sale > 0)::int), avg(sale), null
from ana_hour where not is_stockout and hour between 5 and 22
