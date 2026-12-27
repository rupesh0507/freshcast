# Module 4 M4.2: baselines on all three targets (TRAIN only)

Code `6292a2c`. Series 50,000. Rules: ADR 0004. Truth = observed sales in in-stock hours; forecasts scaled by the in-stock share known at the origin. Pinball = quantile loss over 10/50/90 / (3 x truth). Arms: a raw, b simple fix, c recovered. Eval was not read.

| origin | role | forecast days | rows | fully in stock | partial |
|---|---|---|---|---|---|
| 2024-05-28 | tune | 2024-05-29 to 2024-06-04 | 341,326 | 201,343 | 139,983 |
| 2024-06-04 | compare | 2024-06-05 to 2024-06-11 | 338,859 | 184,990 | 153,869 |
| 2024-06-11 | compare | 2024-06-12 to 2024-06-18 | 339,897 | 175,890 | 164,007 |
| 2024-06-18 | compare | 2024-06-19 to 2024-06-25 | 338,817 | 175,688 | 163,129 |

## Pooled over the comparison folds (4, 11, 18 June); best baseline: **ma7_c**

The 28 May tuning fold is not pooled. Coverage rule (75-85%) applies to fully in-stock days only; partial-day coverage is reported, and scaled quantiles are too narrow there.

| baseline | pinball overall | pinball fully | pinball partial | WAPE (P50) | bias (mean) | 80% cov. fully in stock | 80% cov. partial |
|---|---|---|---|---|---|---|---|
| ma7_c **(best)** | 11.80% (95% CI 11.70% to 11.92%) | 11.92% | 11.69% | 35.20% (95% CI 34.88% to 35.53%) | -4.43% (95% CI -4.75% to -4.12%) | 74.31% (95% CI 74.14% to 74.49%) | 56.17% |
| ma7_b | 11.98% (95% CI 11.86% to 12.10%) | 12.60% | 11.34% | 36.03% (95% CI 35.70% to 36.38%) | -1.18% (95% CI -1.50% to -0.86%) | 76.64% (95% CI 76.47% to 76.80%) | 62.79% |
| ma28_b | 12.16% (95% CI 12.04% to 12.29%) | 12.65% | 11.67% | 37.08% (95% CI 36.73% to 37.45%) | -1.73% (95% CI -2.18% to -1.31%) | 75.22% (95% CI 75.01% to 75.41%) | 61.73% |
| ma28_c | 12.19% (95% CI 12.07% to 12.32%) | 12.23% | 12.16% | 36.81% (95% CI 36.47% to 37.18%) | -4.94% (95% CI -5.37% to -4.52%) | 72.90% (95% CI 72.68% to 73.10%) | 55.06% |
| ma7_a | 12.95% (95% CI 12.84% to 13.06%) | 11.70% | 14.23% | 37.49% (95% CI 37.20% to 37.79%) | -17.20% (95% CI -17.50% to -16.91%) | 74.56% (95% CI 74.39% to 74.74%) | 45.40% |
| ma28_a | 13.26% (95% CI 13.15% to 13.39%) | 12.15% | 14.40% | 38.90% (95% CI 38.61% to 39.22%) | -17.43% (95% CI -17.81% to -17.08%) | 72.37% (95% CI 72.18% to 72.55%) | 45.41% |
| snaive_c | 13.45% (95% CI 13.33% to 13.58%) | 14.24% | 12.64% | 40.61% (95% CI 40.26% to 40.98%) | -4.27% (95% CI -4.59% to -3.96%) | 75.40% (95% CI 75.25% to 75.55%) | 58.42% |
| snaive_a | 14.44% (95% CI 14.32% to 14.56%) | 13.98% | 14.90% | 42.69% (95% CI 42.38% to 43.03%) | -17.10% (95% CI -17.40% to -16.81%) | 76.51% (95% CI 76.35% to 76.68%) | 48.65% |
| snaive_b | 14.47% (95% CI 14.34% to 14.61%) | 15.81% | 13.10% | 43.48% (95% CI 43.09% to 43.87%) | -0.95% (95% CI -1.28% to -0.64%) | 78.04% (95% CI 77.90% to 78.18%) | 63.40% |

Pooled pinball difference vs the best baseline (paired, stores resampled):

| baseline | pinball minus best | folds better than best |
|---|---|---|
| ma7_b | 0.17% (95% CI 0.15% to 0.19%) | 1 of 3 |
| ma28_b | 0.36% (95% CI 0.33% to 0.39%) | 0 of 3 |
| ma28_c | 0.39% (95% CI 0.36% to 0.42%) | 0 of 3 |
| ma7_a | 1.14% (95% CI 1.11% to 1.18%) | 0 of 3 |
| ma28_a | 1.46% (95% CI 1.41% to 1.50%) | 0 of 3 |
| snaive_c | 1.65% (95% CI 1.62% to 1.68%) | 0 of 3 |
| snaive_a | 2.63% (95% CI 2.59% to 2.67%) | 0 of 3 |
| snaive_b | 2.67% (95% CI 2.62% to 2.71%) | 0 of 3 |

## Every fold

| baseline | origin | pinball | pinball fully | pinball partial | WAPE | bias | cov. fully | cov. partial |
|---|---|---|---|---|---|---|---|---|
| ma7_c | 2024-05-28 (tuning) | 11.65% | 12.04% | 11.13% | 35.42% | 3.83% | 75.38% | 61.43% |
| ma7_c | 2024-06-04 | 11.89% | 12.17% | 11.58% | 35.75% | -1.29% | 75.22% | 58.03% |
| ma7_c | 2024-06-11 | 11.90% | 12.66% | 11.16% | 35.68% | -0.93% | 72.91% | 58.52% |
| ma7_c | 2024-06-18 | 11.65% | 11.03% | 12.26% | 34.29% | -10.26% | 74.76% | 52.06% |
| ma7_b | 2024-05-28 (tuning) | 12.06% | 12.83% | 11.04% | 36.77% | 7.15% | 77.29% | 68.00% |
| ma7_b | 2024-06-04 | 12.10% | 12.86% | 11.26% | 36.66% | 1.78% | 77.78% | 64.53% |
| ma7_b | 2024-06-11 | 12.27% | 13.56% | 11.02% | 37.01% | 2.42% | 74.71% | 64.50% |
| ma7_b | 2024-06-18 | 11.61% | 11.53% | 11.69% | 34.61% | -6.93% | 77.36% | 59.42% |
| ma28_b | 2024-05-28 (tuning) | 12.23% | 13.12% | 11.06% | 37.71% | 8.52% | 75.31% | 66.78% |
| ma28_b | 2024-06-04 | 12.46% | 13.29% | 11.53% | 37.96% | 4.19% | 74.18% | 63.14% |
| ma28_b | 2024-06-11 | 12.11% | 13.09% | 11.16% | 37.14% | 1.27% | 74.62% | 63.74% |
| ma28_b | 2024-06-18 | 11.95% | 11.67% | 12.23% | 36.26% | -9.54% | 76.93% | 58.37% |
| ma28_c | 2024-05-28 (tuning) | 12.03% | 12.55% | 11.34% | 37.01% | 4.89% | 73.20% | 60.18% |
| ma28_c | 2024-06-04 | 12.39% | 12.79% | 11.95% | 37.41% | 0.76% | 71.96% | 56.78% |
| ma28_c | 2024-06-11 | 12.04% | 12.57% | 11.53% | 36.68% | -2.01% | 72.75% | 57.38% |
| ma28_c | 2024-06-18 | 12.16% | 11.43% | 12.89% | 36.41% | -12.49% | 74.04% | 51.10% |
| ma7_a | 2024-05-28 (tuning) | 11.89% | 11.29% | 12.68% | 35.60% | -8.94% | 77.63% | 52.95% |
| ma7_a | 2024-06-04 | 12.55% | 11.75% | 13.45% | 36.83% | -12.97% | 76.12% | 49.59% |
| ma7_a | 2024-06-11 | 12.65% | 11.90% | 13.37% | 36.99% | -14.42% | 75.15% | 47.68% |
| ma7_a | 2024-06-18 | 13.56% | 11.47% | 15.64% | 38.50% | -23.34% | 72.34% | 39.15% |
| ma28_a | 2024-05-28 (tuning) | 12.28% | 11.72% | 13.02% | 37.27% | -10.47% | 75.59% | 51.99% |
| ma28_a | 2024-06-04 | 12.89% | 12.27% | 13.59% | 38.12% | -12.55% | 73.09% | 49.42% |
| ma28_a | 2024-06-11 | 12.89% | 12.19% | 13.57% | 38.35% | -14.50% | 73.22% | 47.59% |
| ma28_a | 2024-06-18 | 13.91% | 12.01% | 15.79% | 40.07% | -24.28% | 70.75% | 39.43% |
| snaive_c | 2024-05-28 (tuning) | 13.44% | 14.52% | 12.01% | 40.34% | 4.04% | 76.33% | 63.73% |
| snaive_c | 2024-06-04 | 14.02% | 14.99% | 12.94% | 42.43% | -0.86% | 75.22% | 59.62% |
| snaive_c | 2024-06-11 | 13.71% | 15.03% | 12.42% | 41.29% | -0.99% | 74.73% | 60.24% |
| snaive_c | 2024-06-18 | 12.73% | 12.87% | 12.60% | 38.42% | -10.13% | 76.26% | 55.46% |
| snaive_a | 2024-05-28 (tuning) | 13.58% | 13.80% | 13.29% | 40.71% | -8.64% | 79.44% | 56.56% |
| snaive_a | 2024-06-04 | 14.57% | 14.51% | 14.63% | 43.37% | -12.58% | 77.02% | 51.95% |
| snaive_a | 2024-06-11 | 14.26% | 14.27% | 14.24% | 42.42% | -14.60% | 76.98% | 50.91% |
| snaive_a | 2024-06-18 | 14.48% | 13.25% | 15.70% | 42.34% | -23.25% | 75.50% | 43.25% |
| snaive_b | 2024-05-28 (tuning) | 14.68% | 16.13% | 12.75% | 43.56% | 7.41% | 78.83% | 68.30% |
| snaive_b | 2024-06-04 | 15.04% | 16.53% | 13.39% | 45.32% | 2.30% | 78.41% | 64.72% |
| snaive_b | 2024-06-11 | 14.94% | 16.80% | 13.12% | 44.58% | 2.41% | 77.26% | 64.83% |
| snaive_b | 2024-06-18 | 13.57% | 14.29% | 12.85% | 40.89% | -6.76% | 78.42% | 60.71% |

## Partial days by arm b's rule on the scored day (pooled, reporting only)

| baseline | b rule | rows | pinball | bias |
|---|---|---|---|---|
| ma7_c | share | 463,724 | 11.51% | -18.61% |
| ma7_c | level | 17,281 | 30.29% | -61.74% |
| ma7_c | observed | 0 | n/a | n/a |
| ma7_b | share | 463,724 | 11.17% | -15.74% |
| ma7_b | level | 17,281 | 29.20% | -60.51% |
| ma7_b | observed | 0 | n/a | n/a |
| ma28_b | share | 463,724 | 11.50% | -17.00% |
| ma28_b | level | 17,281 | 29.31% | -60.21% |
| ma28_b | observed | 0 | n/a | n/a |
| ma28_c | share | 463,724 | 11.98% | -19.75% |
| ma28_c | level | 17,281 | 30.40% | -61.43% |
| ma28_c | observed | 0 | n/a | n/a |
| ma7_a | share | 463,724 | 14.05% | -31.05% |
| ma7_a | level | 17,281 | 33.42% | -70.70% |
| ma7_a | observed | 0 | n/a | n/a |
| ma28_a | share | 463,724 | 14.22% | -31.17% |
| ma28_a | level | 17,281 | 33.15% | -69.35% |
| ma28_a | observed | 0 | n/a | n/a |
| snaive_c | share | 463,724 | 12.47% | -18.66% |
| snaive_c | level | 17,281 | 30.67% | -62.74% |
| snaive_c | observed | 0 | n/a | n/a |
| snaive_a | share | 463,724 | 14.72% | -31.00% |
| snaive_a | level | 17,281 | 33.75% | -71.48% |
| snaive_a | observed | 0 | n/a | n/a |
| snaive_b | share | 463,724 | 12.94% | -15.87% |
| snaive_b | level | 17,281 | 29.79% | -61.73% |
| snaive_b | observed | 0 | n/a | n/a |

## Arms compared within each baseline (pooled, paired, stores resampled)

Pinball(c) - pinball(other) on the same rows; below 0 favours c. A result is 'clear' only if fully in-stock and partial days agree in direction, otherwise 'inconclusive' (ADR 0004). Fully in-stock days are quieter than average, which favours a lower forecast (raw sales, arm a); partial days favour arm b, which is built with the same in-stock share used in scoring.

| baseline | comparison | overall | fully in stock | partial | wording |
|---|---|---|---|---|---|
| ma7 | c vs a | -1.14% (95% CI -1.18% to -1.11%) | 0.22% (95% CI 0.18% to 0.26%) | -2.54% (95% CI -2.59% to -2.49%) | inconclusive |
| ma7 | c vs b | -0.17% (95% CI -0.19% to -0.15%) | -0.68% (95% CI -0.71% to -0.66%) | 0.35% (95% CI 0.33% to 0.37%) | inconclusive |
| ma28 | c vs a | -1.07% (95% CI -1.10% to -1.03%) | 0.08% (95% CI 0.03% to 0.13%) | -2.24% (95% CI -2.28% to -2.20%) | inconclusive |
| ma28 | c vs b | 0.03% (95% CI 0.02% to 0.04%) | -0.42% (95% CI -0.43% to -0.40%) | 0.49% (95% CI 0.47% to 0.51%) | inconclusive |
| snaive | c vs a | -0.98% (95% CI -1.03% to -0.94%) | 0.26% (95% CI 0.22% to 0.31%) | -2.26% (95% CI -2.31% to -2.21%) | inconclusive |
| snaive | c vs b | -1.02% (95% CI -1.04% to -1.00%) | -1.57% (95% CI -1.61% to -1.53%) | -0.46% (95% CI -0.48% to -0.43%) | clear |

Bias uses the mean forecast (ADR 0004). For these baselines the mean forecast is their point forecast, which is also their P50, so bias is unchanged: old (P50) vs new (mean) below.

| baseline | bias old (P50) | bias new (mean) |
|---|---|---|
| ma7_c | -4.43% | -4.43% |
| ma7_b | -1.18% | -1.18% |
| ma28_b | -1.73% | -1.73% |
| ma28_c | -4.94% | -4.94% |
| ma7_a | -17.20% | -17.20% |
| ma28_a | -17.43% | -17.43% |
| snaive_c | -4.27% | -4.27% |
| snaive_a | -17.10% | -17.10% |
| snaive_b | -0.95% | -0.95% |

## Scoring-bias test (ma7, 536,568 fully in-stock rows with a real stockout pattern copied on)

Shift = pinball on the masked in-stock hours - pinball on the full-day truth. The claim 'remaining bias favours arm a' holds vs an arm if shift(a) - shift(arm) has a CI below 0.

| arm | shift |
|---|---|
| a | 1.50% (95% CI 1.47% to 1.53%) |
| b | 1.45% (95% CI 1.41% to 1.48%) |
| c | 1.55% (95% CI 1.51% to 1.58%) |

| comparison | shift(a) - shift(other) | claim holds |
|---|---|---|
| a vs b | 0.05% (95% CI 0.04% to 0.07%) | no (assumption) |
| a vs c | -0.05% (95% CI -0.06% to -0.03%) | yes |

Limit: this test uses fully in-stock (quieter) days.

Run time 166.3 s; peak RSS 2,487 MB.
