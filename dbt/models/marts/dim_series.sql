-- One row per store-product series. series_id = store_id * 1000 + product_id.
select
    series_id,
    min(store_id) as store_id,
    min(product_id) as product_id,
    count(*) filter (where split = 'train') as n_train_days,
    count(*) filter (where split = 'eval') as n_eval_days
from {{ ref('stg_daily') }}
group by series_id
order by series_id
