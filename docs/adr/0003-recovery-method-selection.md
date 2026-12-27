# ADR 0003: Demand-recovery method selection, and the change to it

- **Status:** Accepted
- **Date:** 2026-12-27
- **Module:** 3 (hidden demand recovery)

## Context

Module 3 compares four demand-recovery methods on the TRAIN split. The windows are Fit
(28 Mar–28 May), Tune (29 May–11 Jun) and Test (12 Jun–25 Jun). Settings are tuned on the last
14 Fit days, Methods are chosen on Tune, and Test is used once, at the end.

The methods are scored on three sets of cases:

- **Test A:** fake stockouts created by depletion on fully in-stock days.
- **Test B:** real stockout patterns copied onto fully in-stock days.
- **Check C:** in-stock hours on REAL stockout days, ending at least 3 hours before the first
  stockout, hidden and recovered. It is the only check on real stockout days.

### The first rule and what it selected

The first rule was fixed before any Module 3 results existed, and it is still in
`select.targets` / `select.select`. In both Test A and Test B, a method had to:

- beat method 2 on WAPE, with the CI of the paired difference below zero;
- have bias within ±5%;
- have 80% coverage between 75% and 85%.

The simplest method meeting every target was taken. A more complex one replaced it only if it
was clearly better on Test A: the CI below zero and a relative WAPE cut of at least 5%.

**At code `2b18e05`, this rule selected method 4 (LightGBM) via `all_targets_met`.** The source
is `reports/archive/demand_recovery_2b18e05.json` (SHA-256 `63692ec9…`).

| | Test A WAPE | Test A bias | Test B WAPE | Test B bias | Check C bias |
|---|---|---|---|---|---|
| method 2 | 49.58% | −7.66% | 49.67% | +9.68% | −11.64% |
| method 3 | 49.00% | −3.86% | 48.00% | +6.55% | −6.46% |
| method 3, full-days history | 48.79% | −9.66% | 47.24% | −1.70% | −23.79% |
| method 4 | 46.26% | −1.15% | 44.75% | +2.88% | **−21.46%** |

### Why the first rule is overridden

- **Method 4 met every target but has −21.5% bias on Check C**, the only check on real
  stockout days.
- **Method 4 is trained only on fully in-stock days, and those days are quieter than
  average.** On Tune, fully in-stock days sell 0.891× their expected demand (CI 0.887–0.895).
- **Tests A and B also use only fully in-stock days, so they cannot detect this.**
- **Learning from partly stocked-out days fixes most of it.** Method 3 differs from its
  full-days twin only in learning from all visible hours, and that moves Check C from −23.8%
  to −6.5%.

**Timing.** The override was decided on 2026-12-27 from **Tune results only**, before the Test
window was used. This is the last change to methods before the final Test.

## Decision

### 1. A new candidate: method 4b

Method 4b uses the same features and LightGBM settings as method 4: the same objectives,
early stopping, conformal bins and a 4.5M training-row cap (half A-style, half B-style).

**Training days.** It trains on in-stock hours from ALL Fit-train days, including days that
later sold out. "Possibly not on sale" (NOS) days are excluded. Method 4 stays in the report as
a comparison only.

**Building the training cases.** The same fake gaps as method 4 are placed on every non-NOS
day.

- **A-style cases** (fake depletion with run-out hour k):
  - used only if the real first stockout τ is after k;
  - hidden hours are those after k;
  - targets are hidden hours before τ.
- **B-style cases** (a donor stockout pattern):
  - used only if τ is after the last visible hour, so every visible hour is really in stock;
  - targets are hidden hours before τ.

**Two guarantees:**

- **A flagged hour is never a target.**
- **The model never sees anything that reveals a later sell-out.** The hours shown as
  unavailable are exactly the fake gap and never include real flags, and every visible hour
  is really in stock. A case on a day that later sold out looks exactly like a case on a day
  that did not.

### 2. Weights (one definition for all cases)

For a training target hour h in a case:

- f = the case's first hidden hour;
- L = the case's last visible hour (−1 if there is none);
- m = max(h, L), the last hour the case needs.

```
weight = 1 / P(really in stock in every hour f..m | in stock in hours 0..f-1)
       = 1 / prod_{j=f}^{m} (1 - lambda_j)
```

λ_j is a discrete-time hazard: the probability that the first stockout of the day starts at
hour j, given the item was in stock in hours 0..j−1.

**How the cases work out:**

- **Evening gaps:** this counts forward from the run-out hour.
- **Morning gaps and multiple gaps:** it also covers the visible hours that come after the gap.
- **"Already out of stock at hour 5"** is the hazard at hour 5 (j = 0).

**What the hazard model uses.** A LightGBM binary model, trained on Fit-train days
(day ≥ 14, non-NOS, with as-of expected demand). λ_j uses only:

- the hour;
- the day type, weekday, category, discount status and activity flag;
- the as-of expected day demand (method 2 cell means, days < d) and the expected share of the
  day before hour j;
- **same-day sales up to hour j−1 only**, compared with expected sales up to then and with the
  expected day;
- the series' as-of share of past days that had sold out by hour j;
- yesterday's stock state: flagged in the last modelled hour, and sold out by hour j.

**Cap.** Weights are capped at the 99th percentile of the 4b training-row weights. The same cap
value applies to the hold-out. The cap, the share of weights capped and the largest raw weight
are reported.

**Hold-out.** Early stopping and the objective choice use the Fit hold-out, built the same way
and weighted the same way.

- Hold-out WAPE and the conformal intervals use complete cases only: every hidden hour is
  really in stock.
- A complete case's weight is 1 / P(in stock f..max(last hidden hour, L)), which is the
  largest of its row weights.

### 3. Weight checks before training 4b (Fit hold-out, out of sample)

1. **Calibration.** Predicted vs actual stockout-start rate among at-risk hours, by hour and by
   decile of predicted probability. Also predicted vs actual share still in stock at each hour.
2. **Balance.** At each hour h, the days still in stock at h are weighted by
   1 / P(in stock in hours 0..h), capped. That mix is compared with ALL hold-out days on:
   - expected day demand: standardised mean difference of its log;
   - category: total variation distance;
   - day type: difference in holiday share.
3. **Effective sample size** by hour, (Σw)² / Σw², for training and hold-out rows, and the
   share of weights capped.

**STOP rule (fixed now).** For each of the three covariates, average the absolute imbalance over
the 18 hours, unweighted and weighted. If weighting makes the average worse for ANY of the three,
4b and unweighted 4b are not trained. The run reports the checks and selects nothing, and I
stop and report it. These checks are reported in full even if they look poor.

### 4. Calibrating Check C ("simulated C")

**Why it is needed.** Selection alone makes Check C negative even for a fair method, so the
size of that effect has to be measured.

**How.** Take Test A fake sell-out days. Let f be the first hidden hour (the hour after the
run-out hour). Hide in-stock hours with index ≤ f − 4, that is hours ending at least 3 hours
before the fake stockout, exactly as Check C does. Cases need f ≥ 4. Score only those hours.

- **Simulated C bias:** the bias on those hidden hours.
- **C gap** = real Check C bias − simulated C bias, in percentage points.

**Which Test A version.** The rule uses the **~30% run-out version of Test A (29.3% of Tune
candidate days run out)**, because Check C covers about 29% of real Tune series-days (204,956
cases). The 15.8% (main) and 44.1% versions are also reported. If the selected method would
differ between versions, the report says so.

### 5. Unweighted 4b (comparison only, not a candidate)

Unweighted 4b uses the same training and hold-out rows as 4b, with all weights equal to 1 for
training, early stopping, the objective choice and the conformal intervals. It shows whether
4b's change comes from the wider training days or from the weights.

### 6. The new selection rule (fixed before 4b was seen)

**Candidates:** methods 3 and 4b. Method 4 is a comparison only.

A candidate passes if it meets all three:

- a) it beats method 2 on WAPE in Test A and in Test B, with the paired-difference CI excluding 0;
- b) it has Test A bias within ±5%;
- c) it has a C gap within ±5 points, using the ~30% version.

**Choosing:**

- **Both pass:** keep method 3, unless 4b cuts Test A WAPE by at least 5% relative to method 3
  AND the CI of the paired difference (4b − 3) excludes 0.
- **Only one passes:** choose it.
- **Neither passes all three:** among candidates passing a) and b), choose the smaller absolute
  C gap.
- **None passes a) and b):** STOP; nothing is selected.

The original targets are unchanged and are still reported as met or missed for every method.

### Other decisions recorded here

- **Method 3 grid, widened once on the Fit hold-out only:** kappa adds 3, 5, 10, 20 and 50;
  profile shrinkage k adds 10, 30 and 50. If the best setting is on the new edge, that is
  reported and the grid is not widened again.
- **The run-out hour estimate is removed from the outputs.** The real-data finding stays in
  the report as a known limit, together with the failed result: the methods recovered about a
  fifth of the missed demand and added demand where there was none.

## What the weights can and cannot correct

The weights only correct for what the hazard model can see: earlier same-day sales, as-of
history, the calendar, category, discount status and yesterday's stock state.

They **cannot** correct for unseen causes of selling out. A store ordering less stock on a
certain day, a delivery failure, or a shelf reset all change which days sell out, without
leaving a trace in the features. If such causes are linked to demand, 4b keeps some bias. The
C gap is the check on what remains.

## Consequences

- The report shows both rules: the first one's result (method 4) and the new selection.
- Simulated C has one known mismatch with real Check C. On real days, flagged hours can still
  show small sales (Module 2, Q4: 0.081× in-stock sales), and flags can switch off and back on
  within the day. After a fake run-out, sales are zero and stay hidden.
- Test is still used once, at the end, with `--final`.
