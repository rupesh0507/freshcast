-- One row per series x date x hour, both splits (24 x stg_daily rows).
-- Kept narrow on purpose. Physical order is series, date, hour: int_daily_ordered is already
-- sorted by series and date, and the select-list unnest below emits hours 0..23 per day in
-- place (preserve_insertion_order = true), so no 116M-row sort is needed.
-- `sale` in a stockout hour is a LOWER BOUND on demand, never a true zero.
select
    series_id,
    split,
    dt,
    unnest(range(24))::tinyint as hour,
    unnest(hours_sale) as sale,
    unnest(list_transform(hours_stock_status, lambda x: x = 1)) as is_stockout,
    -- Censoring rule for now: an hour is censored exactly when it is flagged out of stock.
    unnest(list_transform(hours_stock_status, lambda x: x = 1)) as is_censored
from {{ ref('int_daily_ordered') }}
