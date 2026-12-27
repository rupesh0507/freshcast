# Module 4 M4.3: LightGBM on arms a, b, c (TRAIN only)

Code `ef3f09d`. Series 50,000; 1,017,573 scored rows pooled over 4, 11, 18 June. Rules: ADR 0004. Truth = observed sales in in-stock hours; forecasts scaled by the in-stock share known at the origin. WAPE uses P50; bias uses the mean forecast. Eval was not read.

**LightGBM on arm b passes every rule (TiDE still to come in M4.4).** Target rule picks arm **b** (wins: {'c>a': True, 'c>b': False, 'b>a': True}). Provisional selection: **lgbm_b**. Candidate checks: {'wins_vs_best_baseline': True, 'bias_within_5pct': True, 'coverage_fully_75_85': True}.

## Pooled over the comparison folds

| model | pinball overall | pinball fully | pinball partial | WAPE (P50) | bias (mean) | 80% cov. fully | 80% cov. partial |
|---|---|---|---|---|---|---|---|
| lgbm_a | 11.73% (95% CI 11.63% to 11.84%) | 10.47% | 13.02% | 34.77% (95% CI 34.49% to 35.07%) | -16.17% (95% CI -16.49% to -15.88%) | 78.33% (95% CI 78.12% to 78.52%) | 47.94% |
| lgbm_b | 10.66% (95% CI 10.55% to 10.77%) | 10.80% | 10.50% | 32.86% (95% CI 32.57% to 33.17%) | -0.83% (95% CI -1.20% to -0.49%) | 80.20% (95% CI 79.95% to 80.41%) | 67.73% |
| lgbm_c | 10.76% (95% CI 10.65% to 10.87%) | 10.64% | 10.87% | 32.89% (95% CI 32.59% to 33.20%) | -3.74% (95% CI -4.10% to -3.39%) | 77.90% (95% CI 77.66% to 78.11%) | 59.80% |
| lgbm_c_reclags | 10.71% (95% CI 10.60% to 10.82%) | 10.61% | 10.80% | 32.78% (95% CI 32.48% to 33.09%) | -3.96% (95% CI -4.32% to -3.63%) | 77.90% (95% CI 77.64% to 78.10%) | 59.78% |
| lgbm_c_no_disc | 10.83% (95% CI 10.73% to 10.94%) | 10.70% | 10.97% | 33.10% (95% CI 32.81% to 33.41%) | -4.30% (95% CI -4.66% to -3.93%) | 78.13% (95% CI 77.88% to 78.34%) | 59.96% |
| ma7_c | 11.80% (95% CI 11.70% to 11.92%) | 11.92% | 11.69% | 35.20% (95% CI 34.88% to 35.53%) | -4.43% (95% CI -4.75% to -4.12%) | 74.31% (95% CI 74.14% to 74.49%) | 56.17% |

## Each LightGBM arm vs ma7_c (pinball difference, paired; below 0 = better)

| model | pooled | 4 Jun | 11 Jun | 18 Jun | workdays | holidays | folds better | win |
|---|---|---|---|---|---|---|---|---|
| lgbm_a | -0.08% (95% CI -0.12% to -0.03%) | -0.25% (95% CI -0.31% to -0.20%) | -0.96% (95% CI -1.02% to -0.89%) | 0.86% (95% CI 0.79% to 0.94%) | 0.00% (95% CI -0.07% to 0.07%) | -0.20% (95% CI -0.23% to -0.17%) | 2 of 3 | yes |
| lgbm_b | -1.15% (95% CI -1.19% to -1.11%) | -0.68% (95% CI -0.73% to -0.63%) | -1.76% (95% CI -1.80% to -1.71%) | -1.03% (95% CI -1.08% to -0.97%) | -1.07% (95% CI -1.12% to -1.03%) | -1.27% (95% CI -1.31% to -1.23%) | 3 of 3 | yes |
| lgbm_c | -1.05% (95% CI -1.08% to -1.01%) | -0.64% (95% CI -0.69% to -0.59%) | -1.74% (95% CI -1.79% to -1.69%) | -0.79% (95% CI -0.85% to -0.73%) | -0.99% (95% CI -1.04% to -0.94%) | -1.15% (95% CI -1.19% to -1.11%) | 3 of 3 | yes |
| lgbm_c_reclags | -1.10% (95% CI -1.13% to -1.06%) | -0.69% (95% CI -0.73% to -0.64%) | -1.74% (95% CI -1.79% to -1.70%) | -0.88% (95% CI -0.93% to -0.83%) | -1.03% (95% CI -1.08% to -0.98%) | -1.20% (95% CI -1.24% to -1.16%) | 3 of 3 | yes |
| lgbm_c_no_disc | -0.98% (95% CI -1.01% to -0.94%) | -0.67% (95% CI -0.72% to -0.63%) | -1.63% (95% CI -1.67% to -1.58%) | -0.67% (95% CI -0.72% to -0.61%) | -0.92% (95% CI -0.97% to -0.87%) | -1.07% (95% CI -1.11% to -1.03%) | 3 of 3 | yes |

## Arms compared (LightGBM; 'clear' only if fully in-stock and partial days agree)

Fully in-stock days are quieter, which favours a lower forecast (arm a); partial days favour arm b (built with the same in-stock share used in scoring).

| comparison | overall | fully in stock | partial | wording | folds better | win |
|---|---|---|---|---|---|---|
| c_vs_a | -0.97% (95% CI -1.00% to -0.94%) | 0.17% (95% CI 0.14% to 0.22%) | -2.15% (95% CI -2.18% to -2.12%) | inconclusive | 3 of 3 | yes |
| c_vs_b | 0.10% (95% CI 0.10% to 0.11%) | -0.16% (95% CI -0.17% to -0.16%) | 0.37% (95% CI 0.36% to 0.38%) | inconclusive | 0 of 3 | no |
| b_vs_a | -1.07% (95% CI -1.11% to -1.04%) | 0.34% (95% CI 0.30% to 0.38%) | -2.52% (95% CI -2.55% to -2.48%) | inconclusive | 3 of 3 | yes |
| reclags_vs_c | -0.05% (95% CI -0.05% to -0.04%) | -0.03% (95% CI -0.03% to -0.02%) | -0.07% (95% CI -0.08% to -0.06%) | clear | 3 of 3 | yes |
| no_disc_vs_c | 0.07% (95% CI 0.06% to 0.08%) | 0.05% (95% CI 0.04% to 0.06%) | 0.09% (95% CI 0.08% to 0.10%) | clear | 1 of 3 | no |

Secondary arm (c with recovered lags) and the discount/activity sensitivity run are reported only; they are not candidates.

## Every fold

| model | origin | pinball | pinball fully | pinball partial | WAPE | bias | cov. fully | cov. partial |
|---|---|---|---|---|---|---|---|---|
| lgbm_a | 2024-06-04 | 11.64% | 10.87% | 12.49% | 34.93% | -9.70% | 78.76% | 51.03% |
| lgbm_a | 2024-06-11 | 10.94% | 10.07% | 11.79% | 32.99% | -14.35% | 80.23% | 51.97% |
| lgbm_a | 2024-06-18 | 12.51% | 10.45% | 14.55% | 36.20% | -23.43% | 75.99% | 40.98% |
| lgbm_b | 2024-06-04 | 11.21% | 11.77% | 10.60% | 34.54% | 6.38% | 78.49% | 68.73% |
| lgbm_b | 2024-06-11 | 10.14% | 10.60% | 9.70% | 31.46% | 0.65% | 80.86% | 71.00% |
| lgbm_b | 2024-06-18 | 10.62% | 10.09% | 11.15% | 32.64% | -8.43% | 81.34% | 63.51% |
| lgbm_c | 2024-06-04 | 11.25% | 11.58% | 10.89% | 34.61% | 3.73% | 76.58% | 61.57% |
| lgbm_c | 2024-06-11 | 10.16% | 10.39% | 9.93% | 31.44% | -2.45% | 78.97% | 63.60% |
| lgbm_c | 2024-06-18 | 10.85% | 10.00% | 11.70% | 32.67% | -11.39% | 78.23% | 54.31% |
| lgbm_c_reclags | 2024-06-04 | 11.21% | 11.51% | 10.87% | 34.53% | 2.78% | 76.72% | 61.40% |
| lgbm_c_reclags | 2024-06-11 | 10.16% | 10.42% | 9.90% | 31.44% | -2.60% | 78.82% | 63.62% |
| lgbm_c_reclags | 2024-06-18 | 10.76% | 9.96% | 11.56% | 32.43% | -11.05% | 78.21% | 54.40% |
| lgbm_c_no_disc | 2024-06-04 | 11.22% | 11.45% | 10.96% | 34.48% | 2.39% | 77.05% | 61.86% |
| lgbm_c_no_disc | 2024-06-11 | 10.27% | 10.51% | 10.04% | 31.76% | -3.28% | 79.24% | 63.76% |
| lgbm_c_no_disc | 2024-06-18 | 10.98% | 10.16% | 11.79% | 33.09% | -11.03% | 78.16% | 54.35% |
| ma7_c | 2024-06-04 | 11.89% | 12.17% | 11.58% | 35.75% | -1.29% | 75.22% | 58.03% |
| ma7_c | 2024-06-11 | 11.90% | 12.66% | 11.16% | 35.68% | -0.93% | 72.91% | 58.52% |
| ma7_c | 2024-06-18 | 11.65% | 11.03% | 12.26% | 34.29% | -10.26% | 74.76% | 52.06% |

## Partial days whose arm b rule was 'level' (reporting only; not tuned for)

| model | rows | pinball | bias |
|---|---|---|---|
| lgbm_a | 17,281 | 32.98% | -69.34% |
| lgbm_b | 17,281 | 29.28% | -60.73% |
| lgbm_c | 17,281 | 30.36% | -62.15% |
| lgbm_c_reclags | 17,281 | 30.30% | -61.84% |
| lgbm_c_no_disc | 17,281 | 30.38% | -62.33% |
| ma7_c | 17,281 | 30.29% | -61.74% |

## Search (28 May fold only; 12 settings fixed in ADR 0004)

Chosen: num_leaves 31, min_data_in_leaf 100, 300 trees (mean pinball 10.55%).

| num_leaves | min_data_in_leaf | trees | pinball a | pinball b | pinball c | mean |
|---|---|---|---|---|---|---|
| 31 | 100 | 150 | 10.66% | 10.56% | 10.50% | 10.57% |
| 31 | 100 | 300 | 10.66% | 10.52% | 10.46% | 10.55% |
| 31 | 100 | 600 | 10.66% | 10.53% | 10.46% | 10.55% |
| 63 | 200 | 150 | 10.64% | 10.54% | 10.48% | 10.55% |
| 63 | 200 | 300 | 10.64% | 10.53% | 10.47% | 10.55% |
| 63 | 200 | 600 | 10.66% | 10.55% | 10.49% | 10.57% |
| 127 | 500 | 150 | 10.67% | 10.55% | 10.48% | 10.57% |
| 127 | 500 | 300 | 10.69% | 10.56% | 10.50% | 10.58% |
| 127 | 500 | 600 | 10.73% | 10.58% | 10.53% | 10.61% |
| 255 | 1000 | 150 | 10.69% | 10.57% | 10.47% | 10.58% |
| 255 | 1000 | 300 | 10.74% | 10.58% | 10.50% | 10.60% |
| 255 | 1000 | 600 | 10.79% | 10.61% | 10.54% | 10.65% |

## Checks and resources

- Label days end on or before each origin: {'2024-05-28': True, '2024-06-04': True, '2024-06-11': True, '2024-06-18': True}.
- Quantile rows put back in order: {'lgbm_a': 193, 'lgbm_b': 111, 'lgbm_c': 91, 'lgbm_c_reclags': 136, 'lgbm_c_no_disc': 118} (of 1,017,573 rows per model).
- Top features (lgbm_c P50 gain): so_hours28 17.3%, category 14.9%, holiday 11.7%, activity 9.9%, so_hours7 6.7%, trend 5.9%, std28 5.1%, horizon 4.6%, level 3.5%, last_r 3.2%, dow 2.9%, sdow1_r 2.3%.
- Training seconds per model set: {'lgbm_a': 206.6, 'lgbm_b': 204.3, 'lgbm_c': 198.2, 'lgbm_c_reclags': 214.4, 'lgbm_c_no_disc': 194.8}.
- Run time (s): {'search': 1995.4, 'compare_folds': 1161.3, 'total': 3192.4}; peak RSS 2,512 MB.
