-- Q7: profile facts (train): fully in-stock days, demand_type, and the NOS label per series.
select p.series_id, p.n_full_instock_days, p.demand_type,
       n.series_id is not null as has_nos
from ana_profile as p
left join (select distinct series_id from ana_nos_day) as n using (series_id)
order by p.series_id
