# Model card: hidden demand recovery (method 3)

- **Module:** 3
- **Status:** final for Module 3
- **Date:** 2026-12-27

**Sources:**

| what | file | code commit |
|---|---|---|
| Tune results | `reports/demand_recovery.json` | `e64f5b2` |
| Test results | `reports/demand_recovery_final.json` | `701d64d` |
| Recovery on real stockouts | `reports/recovery.json` | `701d64d` |

All three use dataset revision `c374e85…` and the TRAIN split only; eval was never read. Sales
are normalised, so read every number as relative sales, not units or money.

## What it does

When an item is out of stock, its sales understate demand. Method 3 estimates the demand hidden
in out-of-stock (flagged) hours, 05:00–22:59, for each store-product series and day. It works in
three steps:

1. **Expected demand for each hour.** For each hour h, expected demand = L × p_h:
   - L is the series' day level, from earlier days only;
   - p_h is the share of the day's demand that normally falls in hour h. It comes from ALL
     earlier in-stock hours, including those on days that later sold out, and is shrunk towards
     the category profile with k = 100.
2. **A day factor from today's in-stock hours.**
   - f = (κ + Y) / (κ + μ_V), with κ = 3.0.
   - Y is the sales seen today in in-stock hours, and μ_V is the sales expected in those hours.
   - It is a Gamma–Poisson update, so a day with few in-stock sales keeps f close to 1.
3. **The estimate.**
   - Each hidden hour gets max(observed, f × L × p_h).
   - In-stock hours are never changed.
   - The 80% range for the day's total comes from a negative binomial with c = 0.1.

Settings were tuned on the Fit hold-out and then frozen.

## Data and windows

- **Data:** FreshRetailNet-50K, TRAIN split, 50,000 series, 28 Mar–25 Jun 2024.
- **Windows:** Fit 28 Mar–28 May (the last 14 days are the tuning hold-out), Tune 29 May–11 Jun,
  Test 12 Jun–25 Jun. Test was used once.
- **Excluded:** "possibly not on sale" days are not recovered (modelling rules, section 6).

## How it was chosen (ADR 0003)

1. **The first rule selected method 4 (LightGBM).** It was overridden on Tune because method 4
   had −21.5% bias on Check C (real stockout days). Method 4 learns only from fully in-stock
   days, and those sell 0.891× their expected demand.
2. **Method 4b failed its weight check before training, so it was never trained.** 4b would have
   trained on all days, weighted by the chance of still being in stock.
3. **Method 3 was selected through the fallback**, as the only candidate beating method 2 in
   both tests with Test A bias within ±5%. Its C gap, −16.5 points, is reported as a miss.
   Simulated C was later judged not a valid pass/fail test.
4. **The Test results did not and could not change the method.**

## Results: Tune vs Test

Values are method 3 unless stated. The 95% CIs are store bootstrap.

| test | WAPE Tune | WAPE Test | bias Tune | bias Test | 80% coverage Tune | 80% coverage Test |
|---|---|---|---|---|---|---|
| Test A (fake depletion stockouts) | 48.87% | 45.38% | −4.96% | **−10.01%** | 81.8% | 80.4% |
| Test B (real patterns on in-stock days) | 48.15% | 46.91% | +7.24% | +0.59% | 84.6% | 83.7% |
| Check C (real stockout days) | 37.91% | 39.21% | −7.86% | −16.22% | **65.7%** | **64.7%** |

**Against method 2 on Test (WAPE difference):**

- Test A: −1.64 points (CI −1.85 to −1.44).
- Test B: −1.99 points (CI −2.14 to −1.87).

So method 3 beats method 2 in both tests, and the gate for running recovery passed.

**Original targets:**

- **Tune:** missed bias in Test B.
- **Test:** missed bias in Test A (−10.0%).
- Method 4, the comparison, met every original target on Test but had −26.8% bias on Test
  Check C.

## Recovery on real train stockouts

- **Estimated unmet demand is 19.84% of all observed train sales** in the modelled hours, or
  38.4% of observed sales on stockout series-days.
- **Across methods 2–4 the estimate ranges from 17.19% to 19.84%.** Method 3 is the highest.
- **Series-days with a flagged modelled hour: 2,261,240.**
  - 2,212,179 were recovered.
  - 16,375 were not recovered because they are "possibly not on sale".
  - 32,686 were not recovered because the series had no earlier in-stock history.
- **928,581 recovered series-days (42%) carry the low-confidence label.** It is a label only;
  nothing is removed. A series-day gets it for any of these:
  - its category is 5, 7, 15, 16, 22 or 23;
  - its stockout starts at 20:00 or later;
  - it is one of the first 14 days.
- **Checks:**
  - 0 in-stock hours changed;
  - 0 estimates below observed sales, out of 40,407,570 hours checked;
  - eval was not read: the data comes only from train views, and a poisoned-eval test requires
    identical output.
- **Outputs:** `data/recovered/<rev>/recovered_daily.parquet` and `recovered_hourly.parquet`.
  These are never committed.

## Limits: read before using the numbers

- **The 80% ranges are too narrow on real stockout days.** On Check C they covered about 66%
  on Tune (65.7%) and 64.7% on Test, not 80%.
- **Demand lost inside the run-out hour is not included.** The hour in which an item sells out
  sells 1.87× its usual hour, so some demand is likely missed after the item runs out. A
  separate estimate of it failed: it recovered about a fifth of the missed demand and added
  demand where there was none.
- **Shoppers may buy substitutes.** Unmet demand for one item is not the same as lost sales
  for the store.
- **Method 3 underestimates on real stockout days.** Check C bias was −7.9% on Tune and −16.2%
  on Test, and Test A bias was −10.0% on Test. The totals above are more likely too low than
  too high.
- **Selection effects are only partly measured.** Fake stockouts are built on fully in-stock
  days, which are quieter than average. Simulated C mixes this with another effect: items that
  sell out later had slower mornings. It is not a valid pass/fail test.
- **Low-confidence series-days** need care, especially categories with large Tune bias, such as
  category 15 at −60.4%.

## Reproduce

```bash
uv run freshcast evaluate-recovery                                    # Tune (methods 1-4, 4b)
uv run freshcast evaluate-recovery --window test --final --methods 1,2,3,4   # once only
uv run freshcast recover                                              # needs the final gate
```
