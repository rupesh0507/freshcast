# FreshCast status

Updated at the end of every session. Numbers come from `reports/demand_recovery.json` (Tune run
at code `e64f5b2`, 2026-12-27) unless stated otherwise.

**Current module:** 3, hidden demand recovery. We are on TRAIN only and have not used the Test
window. Nothing has been run with `--final` or `recover`.

**State:** STOPPED, because the method 4b weight check failed. **Waiting on a decision from
the project owner.**

## Decisions so far

- **Modules 1–2:** the data foundation, the dbt marts and the stockout analysis. The rules from
  them are in `docs/modelling_rules.md`, ADR 0001 and ADR 0002.
- **Module 3 windows:**
  - Fit 28 Mar–28 May; the last 14 Fit days are the tuning hold-out.
  - Tune 29 May–11 Jun.
  - Test 12 Jun–25 Jun, used once, with `--final`.
- **First selection rule:** it selected method 4 (code `2b18e05`) and was overridden on Tune
  results (ADR 0003). The reason is Check C bias of −21.5% for method 4. The archived run is
  `reports/archive/demand_recovery_2b18e05.json`.
- **ADR 0003 (committed in `4c85c47`, before any 4b code):**
  - method 4b and its weights, and the checks run before training, with a STOP rule;
  - simulated C, using the ~30% run-out Test A for the rule;
  - unweighted 4b as a comparison only;
  - the new selection rule, with candidates 3 and 4b.
- **Method 3 grid widened once:**
  - best setting k = 100, kappa = 3.0, c = 0.1, not on the grid edge;
  - hold-out mean WAPE 48.59% (48.62% before).
- **The run-out-hour estimate is removed from the outputs.** It stays in the report as a known
  limit.

## Result of the last run (Tune, code `e64f5b2`)

**The weight check FAILED, so 4b and unweighted 4b were not trained and nothing was selected**
(`stop_weight_checks_failed`).

Mean absolute imbalance across the 18 hours:

| covariate | unweighted | weighted |
|---|---|---|
| log expected demand (SMD) | 0.0033 | 0.0182 (worse) |
| category (TVD) | 0.0388 | 0.0240 |
| holiday share | 0.0038 | 0.0106 (worse) |

- **The hazard over-predicts the stockout-start rate on the hold-out** at hours 7–22, by about
  10–30% relative; for example, at hour 11 it predicts 2.91% against an actual 2.34%. The
  predicted share still in stock at hour 22 matches: 54.6% predicted, 54.5% actual. The hazard
  model used all 2,000 trees allowed, so early stopping never triggered.
- **Methods 2 and 4 reproduce the archived Tune numbers exactly**, so removing the probe rows
  changed nothing.
- **No method gets within the ±5-point C gap on the ~30% simulated C:** method 2 −19.9,
  method 3 −16.5, method 4 −23.0 points.
- **Simulated C bias is positive for method 2 and rises with the run-out share:** −2.0%, then
  +8.2%, then +18.6%, even though method 2 uses no same-day sales. Simulated C is built on fully
  in-stock days, which sell 0.891× their expected demand, so it likely measures the quiet-day
  effect rather than "selection alone".

## Open items

1. **Decide how to handle the failed weight check.** The ADR 0003 STOP rule applies, and any
   change to the weights or the hazard is a new decision.
2. **Decide whether simulated C measures what was intended.** The method 2 result suggests it
   does not.
3. **Selection is open:** the new rule has not produced a method.
4. **The hazard and weight stage takes 1,987 s.** Most of it is predicting the hazard for every
   Fit day with 2,000 trees.

## Next step

The project owner decides on open items 1–2. Then make the agreed changes (recorded in an ADR
before running), rerun on Tune, and select. Only after that, run the final Test once with
`--final`.
