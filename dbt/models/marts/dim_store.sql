-- One row per store. DISTINCT (not any_value) so a store in two cities would surface as a
-- duplicate store_id and fail the unique test instead of being hidden.
-- management_group_id is NOT here: it belongs to products (see dim_product).
select distinct
    store_id,
    city_id
from {{ ref('stg_daily') }}
order by store_id
