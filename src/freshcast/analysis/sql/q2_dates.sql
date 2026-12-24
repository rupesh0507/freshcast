-- Q2: holiday_flag per date (train). Consistency across rows is reported, not assumed.
select dt, iso_dow, is_weekend, holiday_flag_min, holiday_flag_max, holiday_flag_consistent,
       holiday_flag_share
from ana_date
order by dt
