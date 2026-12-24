-- For every series-day: hourly sales sum to the daily total within reconcile_abs_tol, and the
-- daytime (hours 6..21) stockout count equals stock_hour6_22_cnt exactly.
with h as (
    select
        series_id,
        dt,
        sum(sale) as hourly_sale,
        count(*) filter (
            where is_stockout
              and hour between {{ var('daytime_first_hour') }} and {{ var('daytime_last_hour') }}
        ) as daytime_stockout_hours
    from {{ ref('fct_series_hour') }}
    group by series_id, dt
)
select d.series_id, d.dt, d.sale_amount, h.hourly_sale,
       d.stock_hour6_22_cnt, h.daytime_stockout_hours
from {{ ref('stg_daily') }} as d
left join h using (series_id, dt)
where h.series_id is null
   or abs(h.hourly_sale - d.sale_amount) > {{ var('reconcile_abs_tol') }}
   or h.daytime_stockout_hours <> d.stock_hour6_22_cnt
