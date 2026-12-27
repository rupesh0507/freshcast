# Module 4 plan: daily demand forecast (DRAFT, waiting for approval)

**Goal:** forecast daily demand for each store-product series, 1 to 7 days ahead. Each forecast
gives the 10%, 50% and 90% quantiles, for the ordering module that comes later. No code is
written until this plan is approved. The selection rule below goes into an ADR before any
results are seen.

## 1. Main question

**Does training on recovered demand beat training on raw sales?**

- **Raw arm:** the target is observed daily sales.
- **Recovered arm:** the target is method 3 recovered daily demand, from
  `data/recovered/<rev>/`.

Everything else is identical: the model, the features, the folds and the seeds. The features
are built only from raw sales, stockout hours and calendar data, so only the target differs.

## 2. Backtest and the eval window

**Backtest:** rolling 7-day folds inside train. There are 4 forecast origins: 28 May, 4 Jun,
11 Jun and 18 Jun. Each fold trains on all days up to its origin and forecasts the next 7 days.

**Module 3's Test window (12–25 Jun) is now used data.** It was used to judge recovery, so
folds 3–4 are not untouched. Recovered demand for a day uses only that day and earlier days, so
no future information reaches the targets.

**Eval** is the eval split, 26 Jun–2 Jul. It is used once, at the end:

- the forecast origin is 25 Jun, and horizons 1–7 cover exactly the eval week;
- a committed run-once record guards it, as in Module 3.

## 3. Fair scoring

**Truth is observed sales in in-stock hours, never recovered demand alone.** For each forecast
day:

1. Find the hours that were in stock.
2. Scale the daily forecast by the expected share of the day falling in those hours. The share
   comes from the hourly profile using earlier days only, and both arms use the same profile.
3. Compare the result with observed sales in those hours.

**Handling the quiet-day bias.** Fully in-stock days sell only 0.891× their expected demand, so
scoring on them alone would favour the raw arm. Instead:

- **Primary score:** in-stock hours on ALL days, including days that sold out later.
- **Secondary scores:** reported separately for fully in-stock days, partly stocked-out days,
  and against recovered demand.

Hours before a sell-out are still a selected sample, so per-group bias is shown. If a small bias
remains, it favours the raw arm, so a win for the recovered arm is the conservative case.

## 4. Leakage

Features use only what is known at the forecast origin: lags, rolling means and stockout counts
up to the origin.

| feature | known ahead? | used how |
|---|---|---|
| holiday flag | yes (calendar) | main model |
| discount, activity flag | planned by the retailer, but the data records actual values | main model, treated as planned; a sensitivity run without them |
| weather | no; the data holds recorded weather, not a forecast | excluded from the main model; a sensitivity run only |

A test changes every value after the origin and requires identical features.

## 5. Trend

**First task:** did demand rise in June? Module 3's bias fell from Tune to Test for every
method, which suggests it did. Measure weekly sales in in-stock hours only, divided by each
hour's expected share, as a weekly index with a store-bootstrap CI.

How each model handles a trend: seasonal naive and moving average lag behind it. LightGBM
predicts the ratio to the recent level, with a 7- vs 28-day trend feature, because trees cannot
extrapolate raw values. PyTorch gets inputs scaled by the series' recent mean.

## 6. Models

1. **Seasonal naive:** the same weekday last week.
2. **Moving average:** 7-day and 28-day.
3. **LightGBM:** one global model, with the horizon as a feature and a quantile loss.
4. **PyTorch:** a TiDE-style MLP encoder–decoder, trained on Kaggle or Colab.

**Why TiDE:** it is a simple MLP, so it is fast on a free GPU and easy to test. It takes
known future inputs (holiday, planned discount) and outputs all 7 horizons and all quantiles in
one pass. Its paper (Das et al., 2023) reports accuracy comparable to transformer models at a
fraction of the cost. Only derived feature tables are uploaded, never the raw files; the data's
CC BY 4.0 licence allows this. The notebook is kept in the repo with seeds and pinned versions,
and its results JSON is brought back and committed as a copy.

## 7. Metrics and the selection rule (fixed before results)

**Metrics:** WAPE and bias of the median; pinball loss averaged over the 10%, 50% and 90%
quantiles; and 80% coverage. All have 95% store-bootstrap CIs and paired differences, and are
pooled over the folds.

**Target rule:** use recovered demand only if the recovered arm's pinball loss is lower than the
raw arm's on the primary score, with the CI of the difference below 0. Otherwise keep raw sales,
which is simpler and needs no assumptions.

**Model rule:**

- A model must beat the 7-day moving average on pinball loss (CI below 0), have bias within
  ±5%, and have 80% coverage between 75% and 85%.
- Take the simplest model that passes, in this order: naive, moving average, LightGBM,
  PyTorch. A more complex model replaces it only with a relative pinball gain of at least 3%
  and a CI below 0.
- If none passes, take the lowest pinball loss among models with bias within ±5%, and say so.

## 8. Low-confidence rows (recovered arm)

Train on the 42% of recovered days labelled low confidence in three ways: keep them (weight 1),
down-weight them (0.5), or drop them. The choice uses the same pinball rule; the default is to
keep them.

## 9. Memory, tests, risks and milestones

**Memory:** the daily panel is about 4.9M rows. Training rows (series × weekly origins × 7
horizons) come to about 3.5M rows × 40 float32 features, roughly 0.6 GB, with features built in
DuckDB. This stays well under the 15.6 GB RAM limit.

**Tests:** features are as-of; poisoning eval changes nothing before the final run; fold
boundaries are correct; quantiles come out in order; scoring matches hand-worked cases; the
selection rule works on synthetic results; the eval run-once guard works.

**Risks:** recovered demand is biased low (Check C bias −16% on Test); scoring selection bias
(point 3); the June trend; only 90 days of history, so no yearly seasonality; Colab or Kaggle
environments can drift from the local one; sales are normalised, so results are relative.

**Milestones,** each through the gate and CI:

1. **M4.1:** the daily panel (raw sales, recovered demand, in-stock share, labels), the trend
   check, and ADR 0004 with the rules above.
2. **M4.2:** folds, scoring, seasonal naive and moving average.
3. **M4.3:** LightGBM raw vs recovered, plus the three low-confidence variants.
4. **M4.4:** PyTorch TiDE on Kaggle or Colab, with results imported.
5. **M4.5:** selection on the backtest; eval once; model card; STATUS.
