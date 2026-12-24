-- Q1: per-store sums for cluster bootstrap of night vs daytime measures (train).
-- $night = night hours, $day = daytime hours.
select
    store_id,
    coalesce(sum(sale) filter (where not is_stockout and hour in ($night)), 0) as night_in_sale,
    count(*) filter (where not is_stockout and hour in ($night)) as night_in_n,
    coalesce(sum(sale) filter (where not is_stockout and hour in ($day)), 0) as day_in_sale,
    count(*) filter (where not is_stockout and hour in ($day)) as day_in_n,
    coalesce(sum(sale) filter (where hour in ($night)), 0) as night_sale,
    sum(sale) as total_sale,
    count(*) filter (where is_stockout and hour in ($night)) as night_flagged,
    count(*) filter (where hour in ($night)) as night_n,
    count(*) filter (where is_stockout and hour in ($day)) as day_flagged,
    count(*) filter (where hour in ($day)) as day_n
from ana_hour
group by store_id
order by store_id
