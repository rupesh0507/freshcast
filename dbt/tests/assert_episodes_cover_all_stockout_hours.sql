-- Episodes must account for every flagged hour exactly once, per split.
with e as (select split, sum(n_hours) as episode_hours from {{ ref('fct_stockout_episode') }} group by split),
     h as (select split, count(*) as flagged_hours from {{ ref('fct_series_hour') }}
           where is_stockout group by split)
select coalesce(e.split, h.split) as split, e.episode_hours, h.flagged_hours
from e full outer join h using (split)
where coalesce(e.episode_hours, 0) <> coalesce(h.flagged_hours, 0)
