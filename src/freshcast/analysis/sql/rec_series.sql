-- Demand recovery: series attributes (train-only views). Groupings only, never estimates.
select s.series_id, s.store_id, s.product_id, p.first_category_id, f.demand_type
from ana_series as s
join ana_product as p using (product_id)
left join ana_profile as f using (series_id)
where ($all = 1 or s.series_id in ($ids))
order by s.series_id
