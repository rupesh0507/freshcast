-- Hourly rows must be exactly 24 x daily rows, per split.
with d as (select split, count(*) * 24 as expected from {{ ref('stg_daily') }} group by split),
     h as (select split, count(*) as actual from {{ ref('fct_series_hour') }} group by split)
select coalesce(d.split, h.split) as split, d.expected, h.actual
from d full outer join h using (split)
where d.expected is distinct from h.actual
