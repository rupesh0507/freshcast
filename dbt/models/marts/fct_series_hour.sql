-- One row per series x date x hour, both splits (24 x stg_daily rows).
-- Kept narrow on purpose. Ordered by series, date, hour so later per-series scans are cheap.
-- `sale` in a stockout hour is a LOWER BOUND on demand, never a true zero.
select
    d.series_id,
    d.split,
    d.dt,
    cast(h.hour as tinyint) as hour,
    d.hours_sale[h.hour + 1] as sale,
    d.hours_stock_status[h.hour + 1] = 1 as is_stockout,
    -- Censoring rule for now: an hour is censored exactly when it is flagged out of stock.
    d.hours_stock_status[h.hour + 1] = 1 as is_censored
from {{ ref('stg_daily') }} as d
cross join range(24) as h(hour)
order by d.series_id, d.dt, h.hour
