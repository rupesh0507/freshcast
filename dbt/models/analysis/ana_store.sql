select store_id, city_id from {{ ref('dim_store') }}
