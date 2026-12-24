-- Within a series and split, the next episode must start at least 2 hours after the previous
-- one ends (otherwise they overlap or touch and should have been one episode).
select *
from (
    select series_id, split, start_t, end_t,
           lag(end_t) over (partition by series_id, split order by start_t) as prev_end_t
    from {{ ref('fct_stockout_episode') }}
)
where prev_end_t is not null and start_t <= prev_end_t + 1
