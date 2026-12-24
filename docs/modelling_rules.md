# Modelling rules (from Module 2 evidence)

These rules come from the train-only stockout analysis. Every number below comes from
`reports/stockout_analysis.json`, produced by `freshcast analyse` at code commit `d9f6c9c`
(dataset revision `c374e85…`) on 2026-12-24. Confidence intervals are 95% cluster-bootstrap
intervals (2,000 resamples, seed 20261224; clusters are stores unless stated). Eval was never
read. Sales are normalised, not units or money.

Module 3 must follow these rules or change them with new evidence.

## 1. Hours to model: 05:00–22:59 (hours 5–22)

**Rule:** model hours 5 to 22 inclusive (18 hours). Keep hours 23 and 0–4 in the data, but don't
use them for demand recovery or forecasting targets.

**Evidence (Q1):**
- **The rule was fixed in advance:** model an hour if it carries at least 1% of all train sales.
  Hours 5–22 each pass. Hours 23 and 0–4 carry 0.22%–0.85% each.
- **The edges are narrow.** Hour 5 carries 1.02% and hour 22 carries 1.05%. At a 2% threshold
  the set would be 6–20; at 0.5% it would be 0 and 5–23.
- **Night hours (0–5, 22–23) carry 4.81% of sales** (CI 4.72%–4.90%).
- **An in-stock night hour sells 0.102× an in-stock daytime hour** (CI 0.100–0.103).
- **Night flags look like evening stockouts lasting until the morning restock, not closed
  stores.**
  - The flag rate rises from 5% at 07:00 to 41% at 21:00.
  - Episodes most often start at 17:00, and most often have their last flagged hour at 05:00.
  - 80.3% of train episodes cross midnight (build report).
  - **0 of 898 stores** have nearly all series flagged at night.
- **Decision record:** `src/freshcast/analysis/decisions.py`, committed in `a3010a2` before any
  Q4–Q7 code existed.

## 2. Censored sales

**Rule:** an hour with `is_censored = true` (currently the same as `is_stockout`) has **observed
sales that are a lower bound on demand**.
- Never treat a censored hour as zero demand.
- Never use a censored hour as a demand observation without a censoring-aware method.
- Never describe the gap as "lost sales" before Module 3 estimates it.

**Evidence:**
- **Censored hours aren't empty:** 2.92% of daytime stockout hours in train still record sales
  (417,269 of 14,311,536).
- **Q4:** observed sales in stockout hours are **0.081×** what the same series sells in the same
  hour and day type when in stock (CI 0.078–0.083). Excluding "possibly not on sale" periods
  gives 0.082× (CI 0.080–0.085).
  - Each cell (series × hour × day type) is weighted by its number of stockout hours.
  - 99.8% of stockout hours had an in-stock match.
  - This ratio compares observed sales. **It does not measure lost demand.**
- **Q5 (corrected for selection bias): stockout days are not shown to be higher-demand days.**
  A stockout normally starts because the last item was sold, so the hours just before it
  contain a sale by construction.
  - **Raw ratio:** sales in the 3 hours before a stockout are 1.619× the same hours on
    stockout-free days (CI 1.606–1.631; 1,779,959 episodes).
  - **Null simulation:** constant demand and random stock, with no link between demand and
    stockout days, produce **0.922–4.719** on the same metric, depending on the hidden item
    scale (2–100 items per day) and the flag rule. The real value lies inside that range.
  - **Gap test:** stockouts starting at 14:00 or later, comparing hours 6–9 with control days:
    **1.220** (CI 1.214–1.225; 1,173,441 episodes). The null produces 1.009–1.431, so this is
    also inside the range.
  - **Conditional reading only:** if the true scale is 10 or more items per day, the null gap
    peaks at 1.148, below the real 1.220, which would suggest a modest genuine early-day lift.
    At 2–5 items per day the null reaches 1.20–1.43. The scale is hidden by normalisation, so
    this can't be settled.

**Consequences for Module 3:**
- **Don't assume** sell-out days are higher-demand days, and don't build a "demand uplift on
  stockout days" into recovery from the Q5 ratio.
- **Don't assume the opposite either.** Fully in-stock days *may* understate demand on sell-out
  days. Treat this as an open risk and measure it in validation: the depletion test (fake
  stockouts created by real sales) versus the random-time test.
- **Sales in the hours before a stockout are a valid same-day signal** for that day's level,
  but they carry the selection described above. Methods that use them must be validated on
  fake stockouts created by depletion, not only at random times.
- **ADI and CV² in `mart_series_profile` come from fully in-stock days only.** They describe
  uncensored days, which may not be representative of sell-out days.

## 3. Discount

**Rules:**
1. Use `discount_clean`. It is NULL when the raw discount is 0 or above 1, and the raw value is
   kept in `discount`.
2. Treat `discount_status = 'zero'` as **"discount unknown / special"**, never as 100% off.
   Include `discount_status` as a feature so models can learn the segment.
3. Treat `discount_status = 'above_one'` as unknown (NULL). It covers 34 train rows in 6 series.
4. **Discounts above 0 and below 0.2 are not treated as normal discounts.** There are 172 train
   rows in 75 series (9 products, 4 categories).
   - `activity_flag` is set on **100%** of them, against 38% for discounts of 0.2–1.
   - Their mean daily sale is 1.81, against 0.95 for 0.2–1.
   - **31 of the 75 series (41%) also belong to the discount = 0 segment.**

   **Rule:** add a `discount_status` value `below_0_2`, set `discount_clean` to NULL for these
   rows, and keep the raw value. With only 172 rows, a price-response curve can't be fitted
   reliably below 0.2. Implemented in Module 3's staging change.
5. Handle the **239 series** with any discount = 0 day as a separate segment when checking model
   quality.

**Evidence (Q3, which remains UNRESOLVED):**
- **Size:** 16,039 train rows, 239 series.
- **114 series have discount = 0 on every day.** They span **1 category**, 2 products and 114
  stores. Their mean daily sale is 14.221, against 0.951 for series that never have discount = 0.
- **In the 125 series with both kinds of day:**
  - Discount = 0 days sell **32.98×** their other days (CI 24.25–45.03, series bootstrap).
  - `activity_flag` is set on 2.1% of their zero days, against 60.2% of their other days.
- **Products:** no product has discount = 0 in every row (8 have it in some rows, 857 never), so
  the pattern belongs to store-product series, not whole products.
- **Why it stays unresolved:** no single observable reaches the 90% rule set in advance. The top
  category holds 75.7% of zero series, and the busiest date holds 1.2% of zero rows.
- **Stockout rate:** 35.65% for discount = 0 rows (CI 34.27%–37.04%), against 20.91% for normal
  discounts (Q6).

## 4. Day type and the holiday flag

**Rule:** use `holiday_flag` as recorded for the day type, and don't replace it with a calendar.
If a calendar is needed, the data follows "weekends + official holidays", with one exception
below.

**Evidence (Q2, China calendar used as a stated assumption):**
- `holiday_flag` is the same for every row on each date (0 inconsistent dates).
- **It flags 31 of 90 train dates.** "Weekends + official holidays" gives 32. Removing the
  official make-up workdays gives 29.
- **The data follows the make-up rule for 7 April only.** It treats that Sunday as a workday,
  but still flags the make-up days 28 April and 11 May as holidays.
- **The `holidays` package (0.111) is incomplete for this period.** It omits the weekend days off
  (6 April, 4 May, 5 May) and can't represent make-up workdays at all. The official State
  Council notice is the reference used.

## 5. Weather

**Rule:** use weather **per store and date**, not per city. Treat weather effects as
associations.

**Evidence (Q6):**
- **Weather is per store, not per city.** Stores in the same city report different weather on
  the same date for 1,613 of 1,620 city-dates (precipitation), 1,502 (temperature), 1,556
  (humidity) and 1,472 (wind).
- **Comparing the hottest and coldest third of days within each city:**
  - Temperature: hotter days have a **5.17-point lower** stockout rate (CI −6.07 to −4.58).
  - Humidity: **+3.14 points** (CI +0.82 to +3.95).
  - Precipitation and wind: the intervals include 0.
- **These intervals are rough.** They come from a city bootstrap with only 18 cities.

## 6. Series to exclude or handle separately

**Rule: exclude no series in Module 2.** Carry these labels into Module 3.

| Label | Definition (fixed in advance) | Size (train) | Handling |
|---|---|---|---|
| Possibly not on sale | ≥ 7 consecutive days with all daytime hours (6–21) out of stock | 1,355 series (2.71%), 16,375 series-days, 392,664 flagged hours (1.46% of all flagged hours); longest run 57 days | Don't recover or impute demand inside these periods: the item may not have been offered. Keep the data. |
| Data-sufficiency tier | In-stock observations per modelled hour slot, at threshold T = 10 | sufficient 49,418, partial 581, insufficient 1 | Sufficient: model normally. Partial: model, but report separately and lean on pooling. Insufficient: pool from similar series only. |
| Tier sensitivity | T = 5 / 20 | sufficient 49,648 / 48,702; partial 351 / 1,287; insufficient 1 / 11 | Re-check results at T = 20. |
| `demand_type = insufficient_data` | < 14 fully in-stock days, or < 5 non-zero days among them | 725 series (1.45%) | Don't rely on ADI/CV² for these. |
| Discount = 0 segment | Any day with discount = 0 | 239 series | See section 3. |

**More detail:**
- **Demand types (train):** smooth 44,755, erratic 4,162, lumpy 294, intermittent 64,
  insufficient_data 725.
- **Fully in-stock days per series** (information only): p10 32, median 52, p90 65 of 90.
- **No series is dropped for selling out often.** An item that sells out every evening still
  has its morning slots well observed, and that's exactly the case this project is for.
