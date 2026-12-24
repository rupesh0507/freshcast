-- Demand recovery: hourly sales and stockout flags for the modelled hours (train), unordered;
-- the loader places each row into an array by (series, day, hour).
select series_id,
       date_diff('day', (select min(dt) from ana_date), dt) as day_index,
       hour - $first_hour as hour_index,
       sale,
       is_stockout
from ana_hour_lean
where hour between $first_hour and $last_hour
  and ($all = 1 or series_id in ($ids))
