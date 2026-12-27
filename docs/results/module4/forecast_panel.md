# Module 4 M4.1: daily panel and June trend check (TRAIN only)

Code `8f7c37c`. Series 50,000, days 2024-03-28 to 2024-06-25. Rules: ADR 0004. Sales are normalised.

## Panel

- Series-days 4,500,000; NOS (no target) 16,375; fully in stock 2,238,760; partial 2,244,865; recovered by Module 3 2,212,179 (low confidence 928,581).
- Target b rule used (min share 0.2): share 4,237,179, level 241,458, observed 4,988, nos 16,375.

| rows | target a (raw) | target b (simple fix) | target c (recovered) | b / a | c / a |
|---|---|---|---|---|---|
| all | 4,370,257.1 | 5,460,979.0 | 5,237,117.0 | 1.250 | 1.198 |
| fully_in_stock | 2,111,841.5 | 2,111,841.5 | 2,111,841.5 | 1.000 | 1.000 |
| partial | 2,258,415.5 | 3,349,137.5 | 3,125,275.5 | 1.483 | 1.384 |

Checks: b below observed 0; c below observed 0; fully in-stock days where b differs from a 0, where c differs from a 0 (all must be 0).

## Did demand rise in June? (in-stock hours only)

Implied demand = in-stock sales / expected in-stock share (as-of profile). Index = week vs the base week 2024-04-15 (95% CI, store bootstrap); rows with share >= 0.2 and day >= 14 (3,590,589 series-days).

**June vs May, implied demand: 1.069 (95% CI 1.064 to 1.074)**; fully in-stock days only: 1.082 (95% CI 1.074 to 1.090) (June = 2024-06-01 to 2024-06-25).

| week of | days | series-days | holiday share | days with a stockout | implied index | fully in-stock index |
|---|---|---|---|---|---|---|
| 2024-04-15 | 7 | 323,993 | 29% | 50.2% | 1.000 (95% CI 1.000 to 1.000) | 1.000 (95% CI 1.000 to 1.000) |
| 2024-04-22 | 7 | 325,453 | 29% | 44.6% | 0.948 (95% CI 0.944 to 0.952) | 0.943 (95% CI 0.936 to 0.950) |
| 2024-04-29 | 7 | 327,536 | 71% | 47.3% | 1.014 (95% CI 1.005 to 1.023) | 0.992 (95% CI 0.982 to 1.002) |
| 2024-05-06 | 7 | 327,651 | 29% | 48.5% | 1.056 (95% CI 1.048 to 1.064) | 1.033 (95% CI 1.022 to 1.044) |
| 2024-05-13 | 7 | 333,913 | 29% | 43.5% | 1.029 (95% CI 1.020 to 1.037) | 1.061 (95% CI 1.050 to 1.073) |
| 2024-05-20 | 7 | 335,435 | 29% | 41.8% | 1.035 (95% CI 1.025 to 1.045) | 1.087 (95% CI 1.076 to 1.099) |
| 2024-05-27 | 7 | 335,659 | 29% | 41.6% | 1.033 (95% CI 1.022 to 1.043) | 1.101 (95% CI 1.088 to 1.113) |
| 2024-06-03 | 7 | 332,909 | 29% | 45.0% | 0.994 (95% CI 0.984 to 1.004) | 1.036 (95% CI 1.024 to 1.048) |
| 2024-06-10 | 7 | 334,293 | 43% | 44.5% | 1.095 (95% CI 1.084 to 1.108) | 1.115 (95% CI 1.102 to 1.128) |
| 2024-06-17 | 7 | 334,082 | 29% | 48.0% | 1.188 (95% CI 1.173 to 1.204) | 1.220 (95% CI 1.201 to 1.239) |
| 2024-06-24 | 2 | 94,190 | 0% | 48.4% | 1.131 (95% CI 1.116 to 1.147) | 1.173 (95% CI 1.151 to 1.195) |

Limits: the as-of profile is built from earlier days and the holiday mix differs by week; fully in-stock days are quieter days, so their index is a check only.

Output: data/forecast/c374e85975c82816c495acfa904cc55ab14a47d3/daily_panel.parquet. Run time 30.2 s; peak RSS 1,824 MB.
