-- One row per product with its category path and management group.
-- Measured: each product and each first-level category maps to exactly one management group.
select distinct
    product_id,
    management_group_id,
    first_category_id,
    second_category_id,
    third_category_id
from {{ ref('stg_daily') }}
order by product_id
