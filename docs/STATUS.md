# FreshCast status

Updated at the end of every session. Numbers come from `reports/demand_recovery.json` (Tune run
at code `e64f5b2`, 2026-12-27) unless stated otherwise.

**Current module:** 3, hidden demand recovery. We are on TRAIN only.

**State:** method 3 is SELECTED, through the ADR 0003 fallback. The Test window is about to be
used, once.

## Decisions so far

- **Modules 1–2:** the data foundation, the dbt marts and the stockout analysis. The rules from
  them are in `docs/modelling_rules.md`, ADR 0001 and ADR 0002.
- **Module 3 windows:**
  - Fit 28 Mar–28 May; the last 14 Fit days are the tuning hold-out.
  - Tune 29 May–11 Jun.
  - Test 12 Jun–25 Jun, used once, with `--final`.
- **First selection rule:** it selected method 4 and was overridden on Tune results because of
  Check C bias of −21.5% (ADR 0003). The archived run is
  `reports/archive/demand_recovery_2b18e05.json`.
- **4b failed its pre-training weight check, so it was not trained.** Weighting worsened log
  expected demand (0.0033 → 0.0182) and holiday share (0.0038 → 0.0106).
- **Method 3 is selected through the fallback.** It is the only candidate passing a) and b):
  - Test A WAPE −0.71 points against method 2 (CI −0.88 to −0.53);
  - Test B −1.52 points (CI −1.60 to −1.44);
  - Test A bias −4.96%.

  Its C gap of −16.5 points is reported as a miss.
- **Method 3's settings are frozen:** k = 100, kappa = 3.0, c = 0.1, visible-share history.
- **Simulated C is not a valid pass/fail test.** It mixes quiet days (about +12%) with a
  second selection effect: items that sell out later had slower mornings. It is reported for
  information only.
- **Test results will not change the method.** If method 3 does not beat method 2 in both Test
  A and Test B, recovery is not run.
- **Low-confidence label (a label only):**
  - categories 5, 7, 15, 16, 22 and 23;
  - stockouts whose first hidden hour is 20:00 or later;
  - the first 14 train days.
- **The run-out-hour estimate is removed from the outputs.** It stays in the report as a known
  limit.

## Open items

1. **Future work:** unweighted training on all non-NOS days (wider days for method 4).
2. **Future work:** a valid calibration of Check C to replace simulated C.
3. **The hazard and weight stage takes 1,987 s.** This only matters if 4b is revisited.

## Next step

1. Push and confirm CI is green.
2. Run `evaluate-recovery --window test --final` once, for methods 1–4.
3. If method 3 beats method 2 in both tests, run `recover` with method 3 on all real train
   stockouts.
4. Finish the model card, the report and the README section.
5. Stop. Do not start Module 4.
