-- Q6: stockout rate in modelled hours by factor level, with per-store sums for a store
-- bootstrap (train). $factor is one column expression from a fixed list in code.
select $factor as level, store_id,
       count(*) filter (where is_stockout) as flagged,
       count(*) as n
from ana_hour
where hour in ($hours) and ($exclude_nos = 0 or not is_possibly_not_on_sale)
group by level, store_id
order by level, store_id
