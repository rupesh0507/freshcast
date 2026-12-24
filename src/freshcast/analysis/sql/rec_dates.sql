-- Demand recovery: train dates and day type (holiday_flag is constant per date, Q2).
select dt, holiday_flag_max as holiday_flag
from ana_date
order by dt
