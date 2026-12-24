-- Q5 gap test (train): for stockouts starting at $min_start:00 or later, compare sales in the
-- EARLY hours ($early) with the same hours on control days. The gap between the early window and
-- the stockout means the window cannot contain the sale that emptied the shelf.
-- Control day: no flagged hour in 6..22 (same as Q5). Matched on series + day type, and on
-- discount bucket when such a day exists. Each episode gets exactly one status:
--   left_censored          start not observed
--   starts_outside_window  start hour < $min_start or > 22
--   earlier_stockout       another flagged hour between 06:00 and the start on the same day
--   no_control_day         no control day for this series and day type
--   used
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
    where not left_censored and start_hour between $min_start and 22
),
day_check as (
    select el.episode_id,
           count(*) filter (where h.is_stockout and h.hour < el.start_hour) as earlier_flags,
           sum(h.sale) filter (where h.hour in ($early)) as early_sale
    from eligible as el
    join ana_hour as h
      on h.series_id = el.series_id and h.dt = el.dt and h.hour between 6 and el.start_hour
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
control_early as (
    select c.series_id, c.holiday_flag, c.dbucket, c.dt, sum(h.sale) as early_sale
    from control_days as c
    join ana_hour as h using (series_id, dt)
    where h.hour in ($early)
    group by c.series_id, c.holiday_flag, c.dbucket, c.dt
),
ctrl_matched as (
    select series_id, holiday_flag, dbucket, avg(early_sale) as ctrl
    from control_early group by series_id, holiday_flag, dbucket
),
ctrl_any as (
    select series_id, holiday_flag, avg(early_sale) as ctrl
    from control_early group by series_id, holiday_flag
),
labelled as (
    select ep.episode_id, ep.store_id,
           case
               when ep.left_censored then 'left_censored'
               when ep.start_hour < $min_start or ep.start_hour > 22 then 'starts_outside_window'
               when dc.earlier_flags > 0 then 'earlier_stockout'
               when ca.ctrl is null then 'no_control_day'
               else 'used'
           end as status,
           dc.early_sale,
           cm.ctrl is not null as discount_matched,
           coalesce(cm.ctrl, ca.ctrl) as ctrl_sale
    from ep
    left join day_check as dc using (episode_id)
    left join ctrl_matched as cm
      on cm.series_id = ep.series_id and cm.holiday_flag = ep.holiday_flag
     and cm.dbucket = ep.dbucket
    left join ctrl_any as ca
      on ca.series_id = ep.series_id and ca.holiday_flag = ep.holiday_flag
)
select status, store_id, discount_matched,
       count(*) as n_episodes,
       coalesce(sum(early_sale), 0) as pre_sale,
       coalesce(sum(ctrl_sale), 0) as ctrl_sale
from labelled
group by status, store_id, discount_matched
order by status, store_id, discount_matched
