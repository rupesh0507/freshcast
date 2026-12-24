-- TRAIN ONLY. Narrow hourly rows (no joins) for bulk loading into arrays by demand recovery.
select series_id, dt, hour, sale, is_stockout
from {{ ref('fct_series_hour') }}
where split = 'train'
