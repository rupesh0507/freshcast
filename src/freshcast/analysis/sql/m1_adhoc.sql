-- Module 1 ad hoc figures (docs/data_dictionary.md), now tracked and re-derived from the
-- train-only views.
with whole_zero as (
    select series_id from ana_daily group by series_id
    having bool_and(discount_status = 'zero')
)
select
    (select count(*) from ana_daily where discount_status = 'zero') as discount_zero_rows,
    (select count(distinct series_id) from ana_daily where discount_status = 'zero')
        as discount_zero_series,
    (select count(*) from whole_zero) as discount_zero_whole_series,
    (select avg(sale_amount) from ana_daily where discount_status = 'zero') as mean_sale_discount_zero,
    (select avg(sale_amount) from ana_daily where discount_status <> 'zero') as mean_sale_discount_other,
    (select count(*) from ana_daily where discount_status = 'above_one') as discount_above_one_rows,
    (select max(discount) from ana_daily) as max_discount,
    (select count(*) from ana_hour where is_stockout and hour between 6 and 21 and sale > 0)
        as oos_daytime_hours_with_sale,
    (select count(*) from ana_hour where is_stockout and hour between 6 and 21) as oos_daytime_hours,
    (select avg((abs(sale_amount * 10 - round(sale_amount * 10)) < 1e-9)::int) from ana_daily)
        as share_daily_multiple_of_0_1,
    (select min(sale_amount) from ana_daily where sale_amount > 0) as min_positive_daily_sale,
    (select min(sale) from ana_hour where sale > 0) as min_positive_hourly_sale,
    (select avg(is_stockout::int) from ana_hour where hour in (0, 1, 2, 3, 4, 5, 22, 23))
        as night_flag_share,
    (select avg(holiday_flag) from ana_daily) as holiday_flag_mean,
    (select avg(activity_flag) from ana_daily) as activity_flag_mean
