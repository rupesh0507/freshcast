-- TRAIN ONLY.
select dt, iso_dow, day_name, is_weekend, holiday_flag_min, holiday_flag_max,
       holiday_flag_consistent, holiday_flag_share
from {{ ref('dim_date') }}
where split = 'train'
