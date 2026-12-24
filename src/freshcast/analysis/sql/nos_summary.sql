-- "Possibly not on sale" label coverage (train).
select
    (select count(distinct series_id) from ana_nos_day) as nos_series,
    (select count(*) from ana_nos_day) as nos_days,
    (select max(run_days) from ana_nos_day) as longest_run_days,
    (select count(*) from ana_hour where is_possibly_not_on_sale and is_stockout) as nos_flagged_hours,
    (select count(*) from ana_hour where is_stockout) as all_flagged_hours,
    (select count(*) from ana_hour
      where is_possibly_not_on_sale and is_stockout and hour in ($hours)) as nos_flagged_modelled_hours,
    (select count(*) from ana_hour where is_stockout and hour in ($hours)) as all_flagged_modelled_hours,
    (select count(*) from ana_series) as all_series
