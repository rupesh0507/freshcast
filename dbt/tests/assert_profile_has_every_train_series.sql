-- mart_series_profile has exactly one row per series present in TRAIN.
with expected as (select count(distinct series_id) as n from {{ ref('stg_daily') }} where split = 'train'),
     actual as (select count(*) as n from {{ ref('mart_series_profile') }})
select expected.n as expected, actual.n as actual
from expected, actual
where expected.n <> actual.n
