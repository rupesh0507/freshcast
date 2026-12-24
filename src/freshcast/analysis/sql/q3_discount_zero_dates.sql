-- Q3: are discount == 0 days concentrated on particular dates or stores? (train)
with zero_rows as (
    select * from ana_daily where discount_status = 'zero'
),
per_date as (
    select dt, count(*) as c from zero_rows group by dt
),
per_store as (
    select store_id, count(distinct series_id) as c from zero_rows group by store_id
)
select
    (select count(distinct dt) from zero_rows) as n_dates_with_zero,
    (select count(distinct dt) from ana_daily) as n_dates,
    (select max(c) from per_date) as max_zero_rows_one_date,
    (select count(*) from zero_rows) as zero_rows,
    (select count(distinct store_id) from zero_rows) as stores_with_zero,
    (select max(c) from per_store) as max_zero_series_one_store
