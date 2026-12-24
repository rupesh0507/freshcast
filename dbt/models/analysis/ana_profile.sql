-- mart_series_profile is already TRAIN ONLY.
select * from {{ ref('mart_series_profile') }}
