-- TRAIN ONLY. Hourly rows with the daily attributes analysis needs, and the NOS label.
select
    h.series_id,
    h.dt,
    h.hour,
    h.sale,
    h.is_stockout,
    h.is_censored,
    d.store_id,
    d.product_id,
    d.city_id,
    d.first_category_id,
    d.holiday_flag,
    d.activity_flag,
    d.discount_status,
    d.discount_clean,
    n.series_id is not null as is_possibly_not_on_sale
from {{ ref('fct_series_hour') }} as h
join {{ ref('ana_daily') }} as d using (series_id, dt)
left join {{ ref('ana_nos_day') }} as n using (series_id, dt)
where h.split = 'train'
