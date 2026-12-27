# FreshCast status

Updated at the end of every session; last updated 2026-12-27.

**Sources:**

| what | file | code commit |
|---|---|---|
| Tune results | `reports/demand_recovery.json` | `e64f5b2` |
| Test results | `reports/demand_recovery_final.json` | `701d64d` |
| Recovery on real stockouts | `reports/recovery.json` | `701d64d` |

**Current module:** 3, hidden demand recovery. **It is COMPLETE.** Module 4 has not been
started.

## Decisions so far

- **Modules 1–2:** the data foundation, the dbt marts and the stockout analysis. The rules are in
  `docs/modelling_rules.md`, ADR 0001 and ADR 0002.
- **Windows:** Fit 28 Mar–28 May (the last 14 days are the hold-out), Tune 29 May–11 Jun, and
  Test 12 Jun–25 Jun. **Test has now been used, once.** The run-once guard is
  `reports/demand_recovery_final.json`.
- **Selection history (ADR 0003):**
  1. The first rule selected method 4, and it was overridden for Check C bias of −21.5%.
  2. 4b failed its pre-training weight check and was not trained.
  3. Method 3 was selected through the fallback: k = 100, kappa = 3.0, c = 0.1, frozen. Its C
     gap was reported as a miss.
  4. Simulated C is not a valid pass/fail test.
- **Final Test run:**
  - **Gate passed:** method 3 beat method 2 on WAPE in Test A (−1.64 points, CI −1.85 to
    −1.44) and in Test B (−1.99 points, CI −2.14 to −1.87).
  - **Missed target:** Test A bias of −10.0%.
  - **Check C:** bias −16.2%, 80% coverage 64.7%.
- **Recovery:** unmet demand is 19.84% of all observed train sales, with a range of
  17.19%–19.84% across methods 2–4. 2,212,179 series-days were recovered, and 928,581 of them
  are labelled low confidence. All checks passed.
- **Documentation:** the model card is `docs/model_card_demand_recovery.md`, and the README has
  a Module 3 section.

## Open items (future work)

1. **Unweighted training on all non-NOS days**, the wider days, for a learned method.
2. **A valid calibration of Check C** to replace simulated C.
3. **Ranges that are too narrow on real stockout days:** coverage is about 65% against 80%.
4. **Method 3 underestimates on real stockout days** (Test Check C −16.2%, Test A −10.0%), so
   the recovered totals are more likely low than high.
5. **Demand inside the run-out hour** is not recovered.

- **Module 3 accepted by the project owner, with these doc fixes (commit `145ef09`):**
  - the run-once record and copies of the final and recovery reports are committed in
    `docs/results/module3/`;
  - the model card and README now state that the range is a spread across methods, not a CI;
  - they also note that bias fell from Tune to Test, that method 2's handling of missing
    history explains half the gap between methods 3 and 2, and that the category label did not
    replicate on Test.

## Module 4 (in progress)

- **Plan approved with changes.** The rules are fixed in ADR 0004 (commit `a76db07`, before
  any Module 4 result):
  - three LightGBM arms: a raw, b simple fix (minimum share 0.2), c recovered;
  - baselines run on all three targets;
  - coverage judged on fully in-stock days only;
  - tuning on the 28 May origin; selection on 4, 11 and 18 June, needing a pooled CI below 0
    and a win in 2 of the 3 folds;
  - the fallback rule;
  - a test of the scoring-bias claim;
  - leakage rules;
  - low-confidence variants that change training rows only.
- **M4.1 done** (code `8f7c37c`; report `docs/results/module4/forecast_panel.md`).
  - **Daily panel:** 4,500,000 series-days, 16,375 of them NOS with no target. All checks are
    0.
  - **Targets vs raw:** b is 1.250× raw and c is 1.198× raw overall; on partial days, b is
    1.483× and c is 1.384×.
  - **The b rules used:** share 4,237,179 days, level 241,458, observed 4,988.
  - **Trend:** implied demand in June was 1.069× May (CI 1.064–1.074), on in-stock hours only.
    The weekly index rises to 1.188× the 15 Apr base week in the week of 17 June.

## Next step

**M4.2 waits for the project owner:** folds, scoring with the bias test, and the baselines on
all three targets.
