-- TRAIN ONLY.
select * exclude (split)
from {{ ref('fct_stockout_episode') }}
where split = 'train'
