-- One row per stockout episode: a maximal run of consecutive flagged hours in one series.
--
-- Method (gaps and islands) runs on FLAGGED HOURS ONLY (is_stockout), not all 116.4M rows:
--   t   = hour index inside the split: (dt - first date of split) * 24 + hour
--   grp = t - row_number() over (series, split ordered by t)
-- Consecutive flagged hours share the same grp, so each (series, split, grp) is one episode.
--
-- Nights: t is continuous across midnight, so an episode flagged 22:00-05:00 is ONE episode
-- with crosses_midnight = true. Night flags are kept as recorded; whether they mean "closed"
-- is analysed separately (n_daytime_hours counts only hours 6..21).
-- Split boundary: t restarts per split, so no episode spans train -> eval. Episodes touching
-- the first/last hour of their split are marked left_/right_censored (true length unknown).
-- Timestamps: start_ts is the START of the first flagged hour; end_ts is the START of the LAST
-- flagged hour (the episode covers [start_ts, end_ts + 1 hour)).
with bounds as (
    select split, min(dt) as split_start,
           (date_diff('day', min(dt), max(dt)) + 1) * 24 - 1 as last_t
    from {{ ref('dim_date') }}
    group by split
),

flagged as (
    select h.series_id, h.split, h.dt, h.hour, h.sale,
           date_diff('day', b.split_start, h.dt) * 24 + h.hour as t,
           b.last_t
    from {{ ref('fct_series_hour') }} as h
    join bounds as b using (split)
    where h.is_stockout
),

islands as (
    select *, t - row_number() over (partition by series_id, split order by t) as grp
    from flagged
),

episodes as (
    select
        series_id,
        split,
        min(t) as start_t,
        max(t) as end_t,
        arg_min(dt, t) as start_dt,
        arg_min(hour, t) as start_hour,
        arg_max(dt, t) as end_dt,
        arg_max(hour, t) as end_hour,
        count(*) as n_hours,
        count(*) filter (
            where hour between {{ var('daytime_first_hour') }} and {{ var('daytime_last_hour') }}
        ) as n_daytime_hours,
        sum(sale) as sale_in_episode,
        min(t) = 0 as left_censored,
        max(t) = max(last_t) as right_censored
    from islands
    group by series_id, split, grp
)

select
    row_number() over (order by series_id, split, start_t) as episode_id,
    series_id,
    split,
    start_dt,
    start_hour,
    end_dt,
    end_hour,
    start_dt + to_hours(start_hour) as start_ts,
    end_dt + to_hours(end_hour) as end_ts,
    start_t,
    end_t,
    n_hours,
    n_daytime_hours,
    date_diff('day', start_dt, end_dt) + 1 as n_days_spanned,
    start_dt <> end_dt as crosses_midnight,
    left_censored,
    right_censored,
    sale_in_episode
from episodes
order by series_id, split, start_t
