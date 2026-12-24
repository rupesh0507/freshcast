# Data dictionary: FreshRetailNet-50K

- **Source:** Hugging Face `Dingdong-Inc/FreshRetailNet-50K`, commit `c374e85975c82816c495acfa904cc55ab14a47d3`, CC BY 4.0
- **Grain:** one row per **store × product × day**. Each row also holds two 24-value hourly arrays.
- **Splits:** `train` has 4,500,000 rows (90 days, 2024-03-28 → 2024-06-25). `eval` has 350,000 rows
  (7 days, 2024-06-26 → 2024-07-02). Both contain the same 50,000 series across 898 stores,
  865 products and 18 cities. These row counts match the dataset card exactly.
- **Products: 865 (used throughout).** The data has 865 distinct `product_id` values (0–864,
  contiguous, all with sales), and the dataset card says 865. The paper's abstract
  (arXiv:2505.16319, all versions v1–v6) says "863 perishable SKUs". Nothing in the data explains
  the difference of 2, so we use the measured 865 and note the paper's figure here.
- **`management_group_id` belongs to products**, not stores: each product and each first-level
  category maps to exactly one of 7 groups, while 897 of 898 stores carry several.

**Where the numbers come from.** Ranges and rates marked *(report)* come from
`reports/validation_latest.json`, produced at code commit `49951fd` on 2026-12-24. Figures marked
*(ad hoc)* come from one-off DuckDB queries over the raw train file in that same session. The
query for each is given in the text. Quoted descriptions are the card's exact wording. Nothing
here is estimated.

## Columns

"Card dtype" is the type the dataset card declares. "File dtype" is the Arrow type actually in the
Parquet file. "Validated dtype" is the type written to `data/validated/`.

| Column | Card dtype | File dtype | Validated dtype | Card description | Notes |
|---|---|---|---|---|---|
| `city_id` | int64 | int64 | BIGINT | encoded city ID | 18 values. Each store maps to exactly 1 city *(report)* |
| `store_id` | int64 | int64 | BIGINT | encoded store ID | 898 values |
| `management_group_id` | int64 | int64 | BIGINT | encoded management group ID | |
| `first_category_id` | int64 | int64 | BIGINT | encoded level-1 category | |
| `second_category_id` | int64 | int64 | BIGINT | encoded level-2 category | |
| `third_category_id` | int64 | int64 | BIGINT | encoded level-3 category | each product maps to exactly 1 category path *(report)* |
| `product_id` | int64 | int64 | BIGINT | encoded product ID | 865 values |
| `dt` | string | string | **DATE** | "The date" | always `YYYY-MM-DD` and always parses *(report)* |
| `sale_amount` | float64 | double | DOUBLE | "The daily sales quantity after global normalization (Multiplied by a specific coefficient)" | **normalised, unit unknown.** Train range 0–44.9, median 0.7, p99 5.8 *(ad hoc)* |
| `hours_sale` | Sequence(float64) | list\<double\> | DOUBLE[] | "The hourly sales quantity after global normalization (Multiplied by a specific coefficient)" | index *h* = hour *h* (0–23). Always 24 values, and the sum equals `sale_amount` (max abs diff 1.4e-14) *(report)* |
| `stock_hour6_22_cnt` | int32 | int32 | INTEGER | "The number of out-of-stock hours between 6:00 and 22:00" | = count of `hours_stock_status == 1` over **hours 6..21** (16 hours). Observed max is 16 *(report)* |
| `hours_stock_status` | Sequence(int32) | **list\<int64\>** | INTEGER[] | "The hourly out-of-stock status" | **1 = out of stock, 0 = in stock** (see the evidence below). Values are always 0/1 *(report)* |
| `discount` | float64 | double | DOUBLE | "The discount rate (1.0 means no discount, 0.9 means 10% off)" | price multiplier. **0.0 and >1 values exist** (see surprises) |
| `holiday_flag` | int32 | int32 | INTEGER | "Holiday indicator" | 0/1. Mean 0.344 in train *(ad hoc)*. Exact definition unknown |
| `activity_flag` | int32 | int32 | INTEGER | "Activity indicator" | 0/1. Mean 0.378 in train *(ad hoc)*. Probably a promotion, but the card doesn't define it |
| `precpt` | float64 | double | DOUBLE | "The total precipitation" | **unit not stated.** Train 0–42.5, eval 0.49–14.84 *(report)* |
| `avg_temperature` | float64 | double | DOUBLE | "The average temperature" | **unit not stated.** Values look like °C: train 12.06–30.88, eval 26.4–32.29 *(report)* |
| `avg_humidity` | float64 | double | DOUBLE | "The average humidity" | **unit not stated.** Probably % relative humidity: train 27.35–100, eval 51.47–86.38 *(report)* |
| `avg_wind_level` | float64 | double | DOUBLE | "The average wind force" | **unit not stated.** Possibly a force level rather than m/s: train 0.97–3.85, eval 1.05–3.68 *(report)* |

Primary key: (`store_id`, `product_id`, `dt`). It is unique in both splits, and the splits share no
keys *(report)*.

## Meaning of the stock flag: RESOLVED (both pieces of evidence agree)

The card gives no value mapping. We tested two pieces of evidence against thresholds fixed in
code *before* running on real data (`src/freshcast/validation/checks/stock.py`):

**Evidence A: count consistency.** This is the share of rows where the number of hours with
`flag == v` inside the window equals `stock_hour6_22_cnt`. Decision rule: the best hypothesis must
match at least 95% of rows, and the best hypothesis for the other flag value must stay at or
below 50%.

| Hypothesis | train | eval |
|---|---|---|
| flag **1**, hours **6–21** | **100.00%** | **100.00%** |
| flag 1, hours 6–22 | 58.08% | 61.66% |
| flag 0, hours 6–21 | 2.48% | 2.19% |
| flag 0, hours 6–22 | 2.31% | 2.04% |

**Evidence B: sales signal.** This compares mean hourly sales in daytime hours 6–21 by flag value.
Decision rule: the out-of-stock value's mean must be at most 0.5 × the in-stock value's mean.

| | train | eval |
|---|---|---|
| mean hourly sale, flag 0 | 0.07293 | 0.08526 |
| mean hourly sale, flag 1 | 0.00492 | 0.00567 |
| ratio flag 1 / flag 0 | **0.067** | **0.067** |

**Conclusion:** `hours_stock_status == 1` means the item is **out of stock** in that hour. The
"between 6:00 and 22:00" window covers **hours 6 through 21 inclusive**, which is [06:00, 22:00).
Under this rule, `stock_hour6_22_cnt` matches the hourly flags on 100% of rows in both splits
*(report)*. In train, 19.88% of daytime hours are out of stock *(report, sample manifest)*. That
matches the card's "approximately 20%" stockout figure.

## Data surprises and open questions

1. **Sales are normalised by an undisclosed coefficient.** 97.87% of train `sale_amount` values
   are multiples of 0.1, but the smallest positive daily value is 0.06 and the smallest positive
   hourly value is 0.04 *(ad hoc)*. Mean daily sales are 0.9986 in train and 1.1931 in eval
   *(report)*. You can't recover real units from this data. **Treat sales as relative.**
2. **Out-of-stock hours can still record sales.** 417,269 of 14,311,536 out-of-stock daytime hours
   in train (2.92%) have `hours_sale > 0` *(ad hoc*: count of hours 6–21 where flag = 1 and
   sale > 0). The flag most likely means the item was out of stock *for part of the hour*. Module 2
   must not assume an out-of-stock hour has zero sales.
3. **Night hours are often flagged out of stock.** 34.90% of hours 0–5 and 22–23 in train are
   flagged 1 *(ad hoc)*. These hours fall outside `stock_hour6_22_cnt`. **Module 2 (Q1):** the
   evidence fits evening stockouts carried through to the morning restock, not closed stores.
   Episodes most often start at 17:00 and end at 05:00, and 0 of 898 stores have nearly all
   series flagged at night. Hours 5–22 are modelled (see docs/modelling_rules.md).
4. **`discount == 0.0` (warning).** This occurs in 16,039 train rows across 239 series, and 114 of
   those series are 0.0 on every day. Eval has 1,300 rows *(report + ad hoc)*. The mean
   `sale_amount` on these rows is **14.48, against 0.95** for all other rows *(ad hoc)*. That rules
   out "free" (100% off) as an explanation. **The meaning of 0.0 is unresolved.** It may be a
   missing-value code. The rows are kept unchanged. **Module 2 (Q3), still unresolved:**
   - 114 series are 0 every day. They fall in a single category and 2 products.
   - Within mixed series, zero days sell about 33× more, and `activity_flag` is set on only
     2.1% of them.
   - No product is 0 everywhere.
   - `discount_clean` is NULL for these rows.
5. **`discount > 1` (warning).** There are 34 train rows across 6 series, max 1.088 *(report +
   ad hoc)*. That would mean a price increase. Unresolved, and kept unchanged.
6. **Type width.** `hours_stock_status` is stored as `list<int64>`, while the card says
   `Sequence(int32)` *(report, warning)*. The validated layer casts it to `INTEGER[]` only after
   every value has been confirmed to be 0 or 1.
7. **`holiday_flag` is set on 34.4% of train rows** *(ad hoc)*. That's high for public holidays,
   so it may include weekends or local events. **Module 2 (Q2):** it is constant per date and
   flags 31 of 90 train dates. "Weekends + official 2024 holidays" gives 32; the only
   disagreement is 7 April, a make-up workday the data treats as a workday. The make-up days
   28 April and 11 May are still flagged as holidays.
8. **Eval is a different season.** Eval (late June to early July) is warmer and drier than train,
   and has higher mean sales (1.19 vs 1.00) *(report)*. Keep this in mind when judging forecasts.
9. **No gaps or anomalies were found** in dates, null values, duplicate keys, negative sales,
   store→city or product→category mappings, or impossible weather values *(report)*.
