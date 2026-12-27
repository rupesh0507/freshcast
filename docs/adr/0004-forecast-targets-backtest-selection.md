# ADR 0004: Forecast targets, backtest and selection rules (Module 4)

- **Status:** Accepted
- **Date:** 2026-12-27
- **Module:** 4 (daily demand forecast)

**Timing.** These rules were written before any Module 4 result existed. They do not change
after results are seen. The plan is in `docs/plans/module_4.md`.

## Context

Module 4 forecasts daily demand for each store-product series, 1–7 days ahead. Each forecast
gives the 10%, 50% and 90% quantiles, for the later ordering module.

- **Daily demand** means the modelled hours, 05:00–22:59 (modelling rule 1).
- **Data:** TRAIN only until the final eval run. Sales are normalised, not units or money.

## 1. Targets ("arms")

All three arms use LightGBM with the same folds, features, settings and seeds. Only the target
differs. "Possibly not on sale" (NOS) series-days are not training or scoring rows in any arm.

| arm | target for series-day d | complexity |
|---|---|---|
| a | **raw:** observed sales, 05:00–22:59 | 1 (simplest) |
| b | **simple fix:** observed sales in in-stock hours ÷ the day's expected in-stock share | 2 |
| c | **recovered:** method 3 recovered demand (Module 3, `data/recovered/<rev>/`) | 3 |

**Rules for arm b (fixed now):**

- **The share.** share = Σ p_h over the in-stock hours of day d. The profile p_h is method 3's
  as-of hourly profile, built from days before d only (k = 100). Since every training day comes
  before the forecast origin, the share is known at the forecast date.
- **Minimum share: 0.2.**
  - If share ≥ 0.2: b = max(observed sales, in-stock sales ÷ share).
  - If share < 0.2, including days with no in-stock hour: b = max(observed sales, L). L is the
    method 3 as-of expected day level from days before d. With no history, b = observed sales.

**Arm c:**

- For series-days with a stockout, c = method 3's recovered total.
- On fully in-stock days, c = observed sales.
- On days where recovery had no history, c = observed sales, as in Module 3.

**Main comparisons:** c vs a, and c vs b. **If c does not beat b, the report says so plainly and
the simpler target is used.**

**Secondary, not a candidate:** arm c with lag features also built from recovered demand. Its
results are reported for information only.

## 2. Features and leakage

Features use only what is known at the forecast origin: lags, rolling means, stockout counts up
to the origin, and calendar data.

| input | known ahead? | used how |
|---|---|---|
| holiday flag | yes (calendar) | main model |
| discount, activity flag | planned by the retailer, but the data records actual values | main model, treated as planned; sensitivity run without them |
| weather | no; the data holds recorded weather, not a forecast | not in the main model; sensitivity run only |
| stock flags after the origin | no | **scoring only, never features** |

**Leakage test.** Change all data after the origin: sales, stock flags, labels and recovered
demand. The forecasts must stay identical.

## 3. Folds

- **Horizons:** 1–7 days after each origin.
- **Tuning:** the **28 May** origin only. Hyperparameters and early stopping are set there.
- **Comparison and selection:** the **4 June, 11 June and 18 June** origins. Their forecast
  weeks (5–25 June) were **also used in Module 3** (Tune, then Test), so they are not untouched.
- **Eval (26 Jun–2 Jul):** used once, at the end, from a 25 June origin, behind a committed
  run-once record.

## 4. Scoring

**Truth.** Truth is observed sales in the in-stock hours of each forecast day, never recovered
demand alone.

- The forecast is scaled by that day's expected in-stock share, using the hourly profile known
  at the origin.
- Every arm, baseline and variant uses the same scaled profile.

**Groups:**

- **Overall:** all scored rows.
- **Fully in-stock days:** no flagged modelled hour, so no scaling is needed.
- **Partial days:** some hours flagged, so the forecast is scaled.

WAPE, bias and pinball loss (10/50/90) are reported for all three groups.

**Coverage.** The 80% coverage rule (75–85%) applies to **fully in-stock days only**.

- Partial days are reported separately and not judged by the rule.
- **Scaled quantiles are too narrow on partial days.** Scaling does not add the uncertainty in
  the share itself.

**CIs.** 95% store-bootstrap CIs and paired differences, pooled over the three comparison folds
and also shown per fold.

**The scoring-bias claim.** The claim is that any bias remaining after in-stock-hour scoring
favours the raw arm. It is **tested in M4.2**:

1. Copy real stockout patterns onto fully in-stock days in the comparison folds.
2. Score each arm both on the in-stock hours and on the known full-day truth.
3. The claim holds if the in-stock-hour score shifts in arm a's favour compared with the
   full-day score, with CI below 0.

If the test does not show this, the claim is reported as an **assumption**. Even this test uses
fully in-stock (quieter) days, which is a stated limit.

## 5. Baselines

Seasonal naive (same weekday last week), 7-day moving average and 28-day moving average, each
run on **all three targets**, a, b and c.

- **Their quantiles:** the series' own residual quantiles from before the origin.
- **The best baseline:** the one with the lowest pooled pinball loss over the comparison folds.

## 6. Selection rules

**A "win"** for X over Y means both:

- the pooled paired pinball-loss difference (X − Y) has a 95% CI below 0;
- X has lower pinball loss than Y in **at least 2 of the 3** comparison folds.

**Target choice (LightGBM).** Take the simplest target in the order a, b, c that no more complex
target wins against. So c is used only if c wins against both a and b.

**Model choice.** Candidates are LightGBM, on the chosen target, and TiDE (PyTorch). A model
passes if it:

1. wins against the **best baseline**;
2. has overall bias within ±5%;
3. has 80% coverage of 75–85% on fully in-stock days.

**Which model is taken:**

- **The simplest passing model,** in the order LightGBM, then TiDE. A more complex model
  replaces it only if it wins against it AND cuts pooled pinball loss by at least 3% relative.
- **Fallback:** if no model passes every rule, take the lowest pooled pinball loss among models
  that win against the best baseline, and report the targets missed.
- **If no model wins against the best baseline, use the best baseline.**

**Low-confidence variants (arm c only):** keep (weight 1), down-weight (0.5) or drop the
low-confidence recovered days.

- They change **training rows only**. The scored rows are identical across the three.
- A variant replaces "keep" only if it wins against "keep".

## Consequences

- M4.1 builds the daily panel (the targets for arms a, b and c, in-stock shares, labels) and
  checks the June trend. It produces no forecasts.
- Every rule above is implemented with tests before any comparison is run.

## Additions before any forecast results (2026-12-27, after M4.1)

The selection rules above are unchanged. Nothing in this section changes which target or model
is chosen.

1. **The scoring tilts between arms.**
   - **Partial days may favour arm b.** Arm b divides sales by the in-stock share, and scoring
     multiplies the forecast by that share again.
   - **Fully in-stock days may favour arm c.** These days are quieter than average, and c is
     the lower target.
2. **Wording for c vs b.** The result is called **"clear"** only if fully in-stock days and
   partial days agree in direction. Otherwise it is called **"inconclusive"**. The rule in
   section 6 still picks the target.
3. **The June trend.** In M4.1, implied demand in June was 1.069× May. That rise supports the
   Module 3 explanation for bias falling from Tune to Test, but does not prove it. Possible
   causes, assuming the data is from China, are the Dragon Boat Festival (10 June) and the 618
   shopping event. **The models must not assume the rise continues.** They adapt to recent
   demand, so they lag, not extrapolate.

**Reporting added for M4.2 (reporting only, no rule changes):**

- **Every fold separately and pooled:** pinball loss, WAPE, bias and coverage, for fully
  in-stock days, partial days and overall.
- **28 May is the tuning fold.** It is shown, but left out of the pooled result used for
  selection.
- **Partial days are also split by arm b's rule** on the scored day: share, level or observed.
- **Every arm and baseline uses the same scored rows and the same in-stock shares.** Shares come
  only from data up to the origin day.
- **Pinball loss** = Σ over rows and the quantiles 10%, 50% and 90% of the quantile loss,
  divided by (3 × Σ truth). It is scale-free, like WAPE.
- **Scored rows:** non-NOS series-days in the 7 days after the origin, with at least one
  in-stock hour. A day with no in-stock hour has no truth to score.

## Additions before any LightGBM results (2026-12-27, after M4.2)

The selection rules are unchanged. **The best baseline is `ma7_c`** (M4.2, accepted).

### 1. Correction to the M4.2 wording

"Raw sales is clearly worst" was too strong:

- **Raw (arm a) is worst overall and on partial days.** For `ma7_a` vs `ma7_c`, pinball loss is
  14.23% vs 11.69% on partial days.
- **Raw is best on fully in-stock days**, at 11.70% vs 11.92% for `ma7_c`.

Fully in-stock days are quieter than average, which favours a lower forecast. So c vs a is also
a split result. The "clear only if both groups agree" wording now applies to **c vs a as well as
c vs b**, and the baseline report shows both.

### 2. Which forecast each metric uses

- **WAPE uses P50,** the median forecast.
- **Bias uses the MEAN forecast,** not P50. Sales are skewed, so the median is usually below
  the mean. A median-based bias would make a good model look too low and fail the ±5% rule.
- **Pinball loss and coverage** use P10, P50 and P90.

**For the baselines, the mean forecast is their point forecast,** which was also their P50, so
their bias does not change. The corrected report shows the old and new values side by side, and
the pinball ranking is unchanged. **LightGBM gets a separate mean model** (squared-error loss),
and its bias is measured on that model.

### 3. LightGBM design and search (fixed now, before any LightGBM result)

**Same model for every arm.** Arms a, b and c and the secondary arm share the same features,
settings, training rows and scored rows. Only the training label differs: the secondary arm
adds lag features built from recovered demand.

**Training rows for origin o:**

- **Pseudo-origins:** o − 7, o − 14, o − 21 and o − 28. Each has horizons 1–7.
- **Label days:** o′ + h, so **every label falls on or before o**.
- **NOS days:** label days that are "possibly not on sale" are dropped.

**Label = target ÷ level.** The level is raw sales over the 28 days to the pseudo-origin, plus
0.05. The same level is used for every arm. Predictions are multiplied back by the level.

**Features at the pseudo-origin o′ for target day f.** Each uses data up to o′ only, or
calendar data known ahead:

- **Calendar and plans:** the horizon; the weekday and holiday flag of f; the discount status
  and activity flag of f, treated as planned; the category.
- **Raw sales:** the level; the 7- and 28-day means; the last day; the same weekday 1 and 2
  weeks back; the 28-day standard deviation; the trend (7-day ÷ 28-day mean); the share of zero
  days. The level-dependent ones are also given as ratios to the level.
- **Stock:** the share of days with a stockout and the mean flagged hours per day, each over 7
  and 28 days; in-stock hours on o′; whether o′ was "possibly not on sale".
- **Secondary arm only:** the recovered 7- and 28-day means and the same weekday last week, as
  ratios to the level.

**Models per arm and origin:**

- **Quantiles:** P10, P50 and P90 (quantile loss), plus one mean model (squared error).
- **No calibration.** Ranges are used as trained, and their coverage is reported.
- **Crossing quantiles** are put back in order per row, and how often that was needed is
  reported.

**Search: 12 settings, chosen on the 28 May fold only.** The learning rate is 0.05.

| setting | num_leaves | min_data_in_leaf | trees |
|---|---|---|---|
| 1–3 | 31 | 100 | 150 / 300 / 600 |
| 4–6 | 63 | 200 | 150 / 300 / 600 |
| 7–9 | 127 | 500 | 150 / 300 / 600 |
| 10–12 | 255 | 1000 | 150 / 300 / 600 |

The other settings are fixed: feature_fraction 0.8, bagging_fraction 0.8 (bagging_freq 1),
lambda_l2 1.0, a fixed seed, deterministic mode and 8 threads.

- **How the setting is chosen:** the lowest mean, over arms a, b and c, of overall pinball loss
  on the 28 May fold. The tree count is a checkpoint of one 600-tree run.
- **The mean model** uses the chosen setting.
- **No second round of search** after the selection folds are seen.

**Reported for each arm, pooled, per fold and per day type (holiday flag of the forecast day),
with paired store-bootstrap CIs:**

- comparisons with `ma7_c`;
- c vs a, c vs b, and the secondary arm vs c, overall and for fully in-stock and partial days,
  with the clear or inconclusive wording;
- partial days whose arm b rule was "level", reported separately and not tuned for;
- the discount/activity sensitivity run (arm c, without those two features);
- top features, run time and peak memory.

**Leakage test.** Change all data after the origin: sales, stock flags, NOS, recovered demand
and every target. The forecasts must stay identical, and every label day must be on or before
the origin.

**Status after M4.3.** TiDE (M4.4) is still to come, so M4.3 reports whether LightGBM passes,
and what the fallback would give if the selection were made now.
