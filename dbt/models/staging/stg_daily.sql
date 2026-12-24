-- One row per series x date, both splits, tagged with `split`.
-- series_id = store_id * 1000 + product_id: stable for any subset of the data
-- (product_id < 1000 is enforced by a test).
with unioned as (
    select 'train' as split, * from {{ source('validated', 'train') }}
    union all
    select 'eval' as split, * from {{ source('validated', 'eval') }}
)

select
    cast(store_id * 1000 + product_id as integer) as series_id,
    split,
    dt,
    city_id,
    store_id,
    management_group_id,
    first_category_id,
    second_category_id,
    third_category_id,
    product_id,
    sale_amount,
    hours_sale,
    stock_hour6_22_cnt,
    hours_stock_status,
    discount,
    -- Discounts in (0, 0.2) are not treated as normal discounts (docs/modelling_rules.md s.3):
    -- 172 train rows, activity_flag on all of them, 41% of their series also have discount = 0.
    case when discount >= 0.2 and discount <= 1 then discount end as discount_clean,
    case
        when discount >= 0.2 and discount <= 1 then 'ok'
        when discount > 0 and discount < 0.2 then 'below_0_2'
        when discount = 0 then 'zero'
        when discount > 1 then 'above_one'
        else 'other'
    end as discount_status,
    holiday_flag,
    activity_flag,
    precpt,
    avg_temperature,
    avg_humidity,
    avg_wind_level
from unioned
