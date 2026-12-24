-- TRAIN ONLY. Analysis code may read only ana_* relations (enforced by tests).
select * exclude (split)
from {{ ref('stg_daily') }}
where split = 'train'
