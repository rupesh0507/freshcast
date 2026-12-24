-- Q5: sales in the $k hours BEFORE a stockout starts, vs the same series, same clock hours and
-- same day type on control days (train only).
-- Control day: no flagged hour in hours 6..22 (so an episode's own day is never its control).
-- Each episode gets exactly one status:
--   left_censored          start not observed (episode begins at the first train hour)
--   starts_outside_day     start hour < 6 or > 22: night starts and stockouts already active at 06:00
--   window_before_6        start hour < 6 + k: the k pre-hours would include hours before 06:00
--   pre_hours_not_instock  a pre-hour on the same day is itself flagged
--   no_control_day         no control day for this series and day type
--   used
-- Controls match on discount bucket (status + discount_clean rounded to 0.05) when such a day
-- exists; otherwise on series + day type only (discount_matched = false).
with ep as (
    select e.episode_id, e.series_id, e.start_dt as dt, e.start_hour, e.left_censored,
           d.store_id, d.holiday_flag,
           d.discount_status || ':'
               || coalesce(cast(round(d.discount_clean * 20) / 20 as varchar), '-') as dbucket
    from ana_episode as e
    join ana_daily as d on d.series_id = e.series_id and d.dt = e.start_dt
),
eligible as (
    select * from ep
    where not left_censored and start_hour between 6 + $k and 22
),
pre as (
    select el.episode_id,
           count(*) filter (where not h.is_stockout) as n_instock,
           sum(h.sale) as pre_sale
    from eligible as el
    join ana_hour as h
      on h.series_id = el.series_id and h.dt = el.dt
     and h.hour between el.start_hour - $k and el.start_hour - 1
    group by el.episode_id
),
control_days as (
    select d.series_id, d.dt, d.holiday_flag,
           d.discount_status || ':'
               || coalesce(cast(round(d.discount_clean * 20) / 20 as varchar), '-') as dbucket
    from ana_daily as d
    join (
        select series_id, dt from ana_hour
        where hour between 6 and 22
        group by series_id, dt
        having count(*) filter (where is_stockout) = 0
    ) as clean using (series_id, dt)
),
control_hourly as (
    select c.series_id, c.holiday_flag, c.dbucket, h.hour, avg(h.sale) as mean_sale
    from control_days as c
    join ana_hour as h using (series_id, dt)
    where h.hour between 6 and 21
    group by c.series_id, c.holiday_flag, c.dbucket, h.hour
),
control_any as (
    select c.series_id, c.holiday_flag, h.hour, avg(h.sale) as mean_sale
    from control_days as c
    join ana_hour as h using (series_id, dt)
    where h.hour between 6 and 21
    group by c.series_id, c.holiday_flag, h.hour
),
ctrl as (
    select el.episode_id,
           sum(m.mean_sale) as ctrl_matched,
           count(m.mean_sale) as n_matched_hours,
           sum(a.mean_sale) as ctrl_any,
           count(a.mean_sale) as n_any_hours
    from eligible as el
    cross join range(1, $k + 1) as w(back)
    left join control_hourly as m
      on m.series_id = el.series_id and m.holiday_flag = el.holiday_flag
     and m.dbucket = el.dbucket and m.hour = el.start_hour - w.back
    left join control_any as a
      on a.series_id = el.series_id and a.holiday_flag = el.holiday_flag
     and a.hour = el.start_hour - w.back
    group by el.episode_id
),
labelled as (
    select ep.episode_id, ep.store_id,
           case
               when ep.left_censored then 'left_censored'
               when ep.start_hour < 6 or ep.start_hour > 22 then 'starts_outside_day'
               when ep.start_hour < 6 + $k then 'window_before_6'
               when pre.n_instock < $k then 'pre_hours_not_instock'
               when coalesce(ctrl.n_any_hours, 0) < $k then 'no_control_day'
               else 'used'
           end as status,
           pre.pre_sale,
           coalesce(ctrl.n_matched_hours, 0) = $k as discount_matched,
           case when ctrl.n_matched_hours = $k then ctrl.ctrl_matched
                else ctrl.ctrl_any end as ctrl_sale
    from ep
    left join pre using (episode_id)
    left join ctrl using (episode_id)
)
select status, store_id, discount_matched,
       count(*) as n_episodes,
       coalesce(sum(pre_sale), 0) as pre_sale,
       coalesce(sum(ctrl_sale), 0) as ctrl_sale
from labelled
group by status, store_id, discount_matched
order by status, store_id, discount_matched
