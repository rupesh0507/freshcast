-- Daily rows sorted by series and date, carrying only what the hourly table needs.
-- Sorting here (4.85M rows) instead of in fct_series_hour (116.4M rows) keeps the build inside
-- the DuckDB memory cap: a global ORDER BY over the hourly rows ran out of memory at 4 GB.
select series_id, split, dt, hours_sale, hours_stock_status
from {{ ref('stg_daily') }}
order by series_id, dt
