-- Q4: sales in stockout hours vs in-stock hours, matched on series x hour x day type (train).
-- Day type = the row's holiday_flag. Only modelled hours ($hours). A cell can be compared only
-- if it has at least one stockout hour AND at least one in-stock hour.
-- Weighting: each cell is weighted by its number of stockout hours:
--   ratio = sum over cells of observed sales in stockout hours
--         / sum over cells of (n_stockout_c * mean in-stock sale_c)
-- i.e. observed stockout-hour sales relative to what the same series sold, on average, in the
-- same hour and day type when in stock. $exclude_nos = 1 drops "possibly not on sale" hours.
with cells as (
    select store_id, series_id, hour, holiday_flag,
           count(*) filter (where is_stockout) as n_oos,
           sum(sale) filter (where is_stockout) as sale_oos,
           count(*) filter (where not is_stockout) as n_in,
           avg(sale) filter (where not is_stockout) as mean_in
    from ana_hour
    where hour in ($hours)
      and ($exclude_nos = 0 or not is_possibly_not_on_sale)
    group by store_id, series_id, hour, holiday_flag
)
select store_id,
       coalesce(sum(sale_oos) filter (where n_oos > 0 and n_in > 0), 0) as num,
       coalesce(sum(n_oos * mean_in) filter (where n_oos > 0 and n_in > 0), 0) as den,
       count(*) filter (where n_oos > 0 and n_in > 0) as cells_used,
       coalesce(sum(n_oos) filter (where n_oos > 0 and n_in > 0), 0) as oos_hours_used,
       coalesce(sum(n_oos) filter (where n_oos > 0 and n_in = 0), 0) as oos_hours_no_instock_match
from cells
group by store_id
having sum(n_oos) > 0
order by store_id
