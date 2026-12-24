-- "Possibly not on sale" label, TRAIN ONLY. Defined before looking at any results:
-- a run of >= nos_min_full_days consecutive days on which every daytime hour (6..21) is out of
-- stock (stock_hour6_22_cnt = 16). All 24 hours of those days carry the label. It is a LABEL,
-- not proof that the item was delisted; no data is removed.
with full_oos as (
    select series_id, dt,
           dt - cast(row_number() over (partition by series_id order by dt) as integer) as grp
    from {{ ref('ana_daily') }}
    where stock_hour6_22_cnt = {{ var('daytime_last_hour') }} - {{ var('daytime_first_hour') }} + 1
),
runs as (
    select series_id, grp, count(*) as run_days, min(dt) as run_start, max(dt) as run_end
    from full_oos
    group by series_id, grp
    having count(*) >= {{ var('nos_min_full_days') }}
)
select f.series_id, f.dt, r.run_start, r.run_end, r.run_days
from full_oos as f
join runs as r using (series_id, grp)
order by f.series_id, f.dt
