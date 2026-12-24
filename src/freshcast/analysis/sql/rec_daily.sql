-- Demand recovery: per series-day attributes (train).
select d.series_id,
       date_diff('day', (select min(dt) from ana_date), d.dt) as day_index,
       d.discount_status,
       d.activity_flag,
       n.series_id is not null as is_possibly_not_on_sale
from ana_daily as d
left join ana_nos_day as n using (series_id, dt)
where ($all = 1 or d.series_id in ($ids))
