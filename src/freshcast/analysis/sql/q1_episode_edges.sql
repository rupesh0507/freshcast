-- Q1: hour at which episodes start (first flagged hour) and end (last flagged hour), train.
-- Episodes cut by the split edges are excluded from the side that was cut.
select 'start' as edge, start_hour as hour, count(*) as n
from ana_episode where not left_censored group by start_hour
union all
select 'end' as edge, end_hour as hour, count(*) as n
from ana_episode where not right_censored group by end_hour
order by edge, hour
