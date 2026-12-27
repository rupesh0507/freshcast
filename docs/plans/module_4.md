# Module 4 plan: daily demand forecast (APPROVED, with changes)

**Goal:** forecast daily demand (05:00–22:59) for each store-product series, 1–7 days ahead.
Each forecast gives the 10%, 50% and 90% quantiles, for the later ordering module.

The exact rules are in **ADR 0004**, written before any results; this page is the short
version.

## 1. Main question: which target?

All three arms use LightGBM with the same folds, features and settings; only the target
differs:

- **a, raw:** observed sales.
- **b, simple fix:** in-stock sales ÷ the day's expected in-stock share.
  - The share comes from the hourly profile using earlier days only, with a minimum share of
    0.2.
  - Below 0.2, or with no in-stock hour, b = max(observed sales, the as-of expected day level).
- **c, recovered:** Module 3 method 3.

**Main comparisons:** c vs a, and c vs b. If c does not beat b, the report says so plainly and
the simpler target is used.

**Secondary, information only:** arm c with lags built from recovered demand.

## 2. Backtest

- **Tuning:** the 28 May origin only.
- **Comparison and selection:** the 4, 11 and 18 June origins, each forecasting 7 days. These
  weeks were also used in Module 3.
- **Eval (26 Jun–2 Jul):** once, at the end, from a 25 June origin, with a committed run-once
  record.

## 3. Fair scoring

**Truth is observed sales in in-stock hours,** with the forecast scaled by the expected
in-stock share known at the origin. Results are shown for fully in-stock days, partial days and
overall.

- **Coverage:** the 80% coverage rule applies to fully in-stock days only. Scaled quantiles are
  too narrow on partial days, which are reported separately.
- **Pinball loss** is reported for both groups and overall.

**The claim that remaining bias favours the raw arm** is tested in M4.2, by copying real
stockout patterns onto fully in-stock days. If the test does not support it, it is reported as
an assumption.

## 4. Leakage

- **Holiday flag:** known ahead; used.
- **Discount and activity flag:** treated as planned, with a sensitivity run without them.
- **Weather:** recorded, not forecast; excluded from the main model.
- **Future stock flags:** used for scoring only, never as features.

A test changes all data after the origin and requires identical forecasts.

## 5. Trend (M4.1)

**Question:** did demand rise in June?

- **Measure:** in-stock sales divided by the expected in-stock share, per series-day, giving a
  weekly index with store-bootstrap CIs.
- **Arms and baselines:** baselines lag behind a trend.
- **LightGBM:** predicts the ratio to the recent level, with a 7- vs 28-day trend feature.
- **TiDE:** gets inputs scaled by the recent mean.

## 6. Models

- **Baselines:** seasonal naive and 7- and 28-day moving averages, each run on **all three
  targets**.
- **Learned models:** LightGBM and TiDE (PyTorch, Kaggle or Colab).

**Why TiDE:** it is a simple MLP, fast on a free GPU. It takes known future inputs, and outputs
all 7 horizons and quantiles in one pass. Its paper (Das et al., 2023) reports accuracy
comparable to transformer models at a fraction of the cost.

**Running it off this machine:** only derived feature tables are uploaded (CC BY 4.0). The
notebook is kept in the repo, and its results JSON is committed as a copy.

## 7. Metrics and selection (fixed before results)

**Metrics:** WAPE, bias, pinball loss (10/50/90) and 80% coverage, with store-bootstrap CIs.

**A win** needs both a pooled CI below 0 **and** a better result in at least 2 of the 3
comparison folds.

**A model must:**

- win against the **best baseline** across all targets;
- have bias within ±5%;
- have 80% coverage of 75–85% on fully in-stock days.

**Choosing:**

- Take the simplest model that passes. A more complex one must win against it and cut pinball
  loss by at least 3%.
- **Fallback:** take the lowest pinball loss among models that win against the best baseline,
  and report the targets missed.
- **If none wins:** use the best baseline.

## 8. Low-confidence rows

Keep them, down-weight them to 0.5, or drop them. This changes **training rows only**; the
scored rows are the same for all three.

## 9. Memory, tests, risks and milestones

**Memory:** the panel is about 4.5M rows, and training rows are about 0.6 GB, well under the
15.6 GB RAM limit.

**Tests:**

- features and forecasts are as-of;
- poisoning eval changes nothing;
- fold boundaries are correct;
- quantiles come out in order;
- scoring matches hand-worked cases;
- the selection rules work on synthetic results;
- the run-once guard works.

**Risks:**

- recovered demand is biased low;
- scoring selection bias;
- the June trend;
- only 90 days of history;
- Colab or Kaggle environments can drift;
- sales are normalised.

**Milestones:**

1. **M4.1:** ADR 0004, the daily panel with the three targets, and the trend check.
2. **M4.2:** folds, scoring with the bias test, and the baselines on all three targets.
3. **M4.3:** LightGBM on arms a, b and c, the secondary arm, and the low-confidence variants.
4. **M4.4:** TiDE.
5. **M4.5:** selection, eval once, model card, STATUS.
