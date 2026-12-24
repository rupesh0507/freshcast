-- Q1: sales and stockout flags by hour of day (train).
select
    hour,
    count(*) as n_hours,
    avg(is_stockout::int) as flag_rate,
    -- exact decimal accumulation: parallel float sums vary in the last digits between runs
    sum(sale::decimal(38, 12))::double as total_sale,
    count(*) filter (where not is_stockout) as n_in_stock,
    avg(sale) filter (where not is_stockout) as mean_sale_in_stock,
    avg(sale) filter (where is_stockout) as mean_sale_stockout,
    avg((sale > 0)::int) filter (where not is_stockout) as share_in_stock_with_sale
from ana_hour
group by hour
order by hour
