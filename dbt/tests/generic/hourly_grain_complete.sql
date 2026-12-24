{% test hourly_grain_complete(model) %}
-- Every (series_id, dt) has exactly 24 rows with 24 distinct hours in 0..23.
-- Together these prove (series_id, dt, hour) is unique without a 116M-key hash table.
select series_id, dt, count(*) as n, count(distinct hour) as n_hours,
       min(hour) as min_hour, max(hour) as max_hour
from {{ model }}
group by series_id, dt
having count(*) <> 24 or count(distinct hour) <> 24 or min(hour) <> 0 or max(hour) <> 23
{% endtest %}
