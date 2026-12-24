-- Q7: per series, in-stock observations in each modelled hour slot over the train days.
-- $exclude_nos = 1 drops days labelled "possibly not on sale" first.
select series_id, hour, count(*) filter (where not is_stockout) as instock_obs
from ana_hour
where hour in ($hours) and ($exclude_nos = 0 or not is_possibly_not_on_sale)
group by series_id, hour
order by series_id, hour
