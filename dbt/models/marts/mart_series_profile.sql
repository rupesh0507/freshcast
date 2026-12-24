-- One row per series, TRAIN ONLY (no eval information can leak into profiles).
--
-- Fully in-stock day: no stockout in hours 6..21 (stock_hour6_22_cnt = 0; equal to the hourly
-- flags by test). ADI and CV2 use fully in-stock days only, so they describe demand that was
-- observed uncensored. CAVEAT: fully in-stock days may be lower-demand days (high-demand days
-- are more likely to sell out), so these values can be biased low.
--
-- Demand type (Syntetos-Boylan, published cut-offs ADI 1.32 / CV2 0.49):
--   insufficient_data when fewer than min_full_instock_days fully in-stock days or fewer than
--   min_nonzero_days non-zero sales among them (rules fixed before seeing results).
with daily as (
    select *
    from {{ ref('stg_daily') }}
    where split = 'train'
),

hourly as (
    select
        series_id,
        count(*) as total_hours,
        count(*) filter (where not is_stockout) as in_stock_hours,
        count(*) filter (
            where hour between {{ var('daytime_first_hour') }} and {{ var('daytime_last_hour') }}
        ) as daytime_hours,
        count(*) filter (
            where not is_stockout
              and hour between {{ var('daytime_first_hour') }} and {{ var('daytime_last_hour') }}
        ) as in_stock_daytime_hours
    from {{ ref('fct_series_hour') }}
    where split = 'train'
    group by series_id
),

per_series as (
    select
        series_id,
        count(*) as n_days,
        avg(sale_amount) as avg_daily_sale,
        avg((sale_amount = 0)::int) as zero_sales_rate,
        count(*) filter (where stock_hour6_22_cnt = 0) as n_full_instock_days,
        count(*) filter (where stock_hour6_22_cnt = 0 and sale_amount > 0) as n_nonzero_full_days,
        avg(sale_amount) filter (where stock_hour6_22_cnt = 0) as avg_sale_full_days,
        avg(sale_amount) filter (where stock_hour6_22_cnt = 0 and sale_amount > 0) as mean_nonzero,
        stddev_samp(sale_amount) filter (
            where stock_hour6_22_cnt = 0 and sale_amount > 0
        ) as sd_nonzero
    from daily
    group by series_id
),

measures as (
    select
        p.*,
        h.total_hours,
        h.in_stock_hours,
        h.daytime_hours,
        h.in_stock_daytime_hours,
        1 - h.in_stock_daytime_hours / h.daytime_hours as stockout_rate_daytime,
        1 - h.in_stock_hours / h.total_hours as stockout_rate_all_hours,
        case when p.n_nonzero_full_days > 0
             then p.n_full_instock_days / p.n_nonzero_full_days end as adi,
        case when p.n_nonzero_full_days >= 2 and p.mean_nonzero > 0
             then power(p.sd_nonzero / p.mean_nonzero, 2) end as cv2
    from per_series as p
    join hourly as h using (series_id)
)

select
    *,
    case
        when n_full_instock_days < {{ var('min_full_instock_days') }}
          or n_nonzero_full_days < {{ var('min_nonzero_days') }}
          or adi is null or cv2 is null then 'insufficient_data'
        when adi < {{ var('adi_cutoff') }} and cv2 < {{ var('cv2_cutoff') }} then 'smooth'
        when adi >= {{ var('adi_cutoff') }} and cv2 < {{ var('cv2_cutoff') }} then 'intermittent'
        when adi < {{ var('adi_cutoff') }} and cv2 >= {{ var('cv2_cutoff') }} then 'erratic'
        else 'lumpy'
    end as demand_type
from measures
order by series_id
