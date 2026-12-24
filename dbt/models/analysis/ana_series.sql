-- Series keys and train-day counts only (eval counts deliberately excluded).
select series_id, store_id, product_id, n_train_days
from {{ ref('dim_series') }}
