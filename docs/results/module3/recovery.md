# FreshCast hidden demand recovery on real train stockouts

Method **3** (frozen settings {'k': 100.0, 'kappa': 3.0, 'c': 0.1, 'version': 'visible_share'}). Code `701d64d`. Series 50,000, days 2024-03-28 to 2024-06-25 (train only). Final Test gate: passed (run 2026-12-27T07:54:24).

## Estimated unmet demand

Unmet demand = recovered minus observed sales in flagged hours 05:00-22:59. Method 3: **19.84% of all observed train sales** (modelled hours); range across methods 2, 3, 4: 17.19% to 19.84%. Sales are normalised, not units or money.

| method | unmet total | % of all observed sales | % of observed on stockout days |
|---|---|---|---|
| 2 cell average (range only) | 751,134.0 | 17.19% | 33.26% |
| 3 profile x day factor **(used)** | 866,860.0 | 19.84% | 38.38% |
| 4 LightGBM, fully in-stock days (comparison) (range only) | 808,868.9 | 18.51% | 35.82% |

Observed sales: all modelled hours 4,370,317.7; on stockout series-days (non-NOS) 2,258,415.5; in the flagged hours of recovered series-days 82,607.6.

## Series-days

- With any flagged modelled hour: 2,261,240.
- Recovered: 2,212,179.
- Not recovered: 16,375 'possibly not on sale' (modelling rule 6: the item may not have been offered); 32,686 with no as-of in-stock history for the series (method 3 has no level to scale, so the estimate equals observed sales).

## By confidence label

Low confidence = category in [5, 7, 15, 16, 22, 23], or first hidden hour 20:00 or later, or one of the first 14 train days (ADR 0003). A label only.

| group | series-days | observed (flagged hours) | unmet m3 | unmet m2 | unmet m4 |
|---|---|---|---|---|---|
| low_confidence | 928,581 | 22,702.6 | 266,415.2 | 201,163.2 | 249,438.6 |
| normal | 1,283,598 | 59,905.0 | 600,444.8 | 549,970.8 | 559,430.2 |

| reason | series-days | observed (flagged hours) | unmet m3 | unmet m2 | unmet m4 |
|---|---|---|---|---|---|
| category = False | 1,688,479 | 71,057.1 | 733,337.1 | 634,413.8 | 688,038.8 |
| category = True | 523,700 | 11,550.5 | 133,522.9 | 116,720.2 | 120,830.1 |
| late_stockout = False | 2,005,074 | 79,748.1 | 856,139.4 | 741,254.3 | 797,227.0 |
| late_stockout = True | 207,105 | 2,859.5 | 10,720.6 | 9,879.7 | 11,641.9 |
| short_history = False | 1,845,182 | 71,355.6 | 717,582.8 | 658,247.6 | 666,734.4 |
| short_history = True | 366,997 | 11,252.0 | 149,277.1 | 92,886.3 | 142,134.5 |

## By category (largest unmet first)

| group | series-days | observed (flagged hours) | unmet m3 | unmet m2 | unmet m4 |
|---|---|---|---|---|---|
| 4 | 469,940 | 15,556.2 | 232,122.4 | 208,360.9 | 207,897.1 |
| 20 | 237,314 | 8,459.4 | 102,325.6 | 92,481.0 | 104,581.3 |
| 16 | 376,236 | 8,161.6 | 93,932.7 | 81,967.0 | 78,537.8 |
| 21 | 136,836 | 3,901.0 | 83,186.6 | 58,216.4 | 109,316.0 |
| 29 | 205,782 | 23,868.4 | 79,822.4 | 65,355.0 | 70,326.2 |
| 28 | 77,984 | 8,583.5 | 71,476.5 | 60,741.6 | 63,051.6 |
| 10 | 109,099 | 2,056.6 | 55,465.1 | 50,739.4 | 45,444.8 |
| 8 | 112,741 | 2,862.0 | 31,414.9 | 28,995.8 | 26,027.0 |
| 18 | 101,646 | 1,967.0 | 19,236.8 | 17,118.3 | 15,254.3 |
| 5 | 48,806 | 1,050.2 | 18,583.8 | 15,806.4 | 23,375.9 |
| 31 | 70,114 | 422.4 | 18,052.9 | 16,368.2 | 13,950.6 |
| 24 | 59,035 | 1,132.5 | 12,307.4 | 10,915.3 | 9,539.3 |
| 7 | 41,069 | 829.0 | 8,270.7 | 7,399.3 | 6,055.4 |
| 25 | 15,508 | 448.3 | 6,870.9 | 6,117.1 | 5,834.6 |
| 11 | 18,504 | 356.1 | 6,001.8 | 5,622.4 | 5,010.4 |
| 30 | 25,918 | 746.5 | 5,777.7 | 5,115.1 | 4,489.6 |
| 15 | 32,855 | 516.1 | 5,656.3 | 4,993.4 | 5,005.7 |
| 22 | 10,260 | 664.3 | 4,107.4 | 3,854.2 | 4,062.6 |
| 0 | 18,344 | 143.9 | 3,352.2 | 2,823.9 | 2,079.4 |
| 23 | 14,474 | 329.3 | 2,971.9 | 2,699.9 | 3,792.8 |
| 27 | 12,352 | 272.7 | 2,436.6 | 2,270.0 | 1,827.1 |
| 14 | 6,592 | 88.7 | 1,200.9 | 1,136.6 | 1,089.7 |
| 12 | 1,943 | 33.1 | 563.8 | 536.1 | 394.7 |
| 3 | 1,865 | 46.4 | 447.0 | 384.5 | 458.5 |
| 17 | 2,458 | 25.9 | 369.8 | 345.8 | 481.1 |
| 26 | 680 | 28.3 | 335.5 | 250.9 | 300.0 |
| 6 | 2,504 | 31.3 | 312.4 | 281.3 | 437.1 |
| 13 | 922 | 18.5 | 169.6 | 158.3 | 170.7 |
| 1 | 135 | 3.1 | 32.9 | 28.7 | 33.0 |
| 19 | 137 | 3.3 | 26.7 | 23.5 | 20.7 |
| 2 | 32 | 0.3 | 15.6 | 15.7 | 13.2 |
| 9 | 94 | 1.6 | 13.1 | 11.8 | 10.9 |

## By hour (method 3; counts are flagged hours)

| hour | flagged hours | observed | unmet m3 |
|---|---|---|---|
| 5 | 754,030 | 4,108.4 | 6,641.2 |
| 6 | 258,907 | 1,654.5 | 7,266.4 |
| 7 | 202,438 | 696.6 | 12,526.2 |
| 8 | 232,904 | 1,982.2 | 22,608.4 |
| 9 | 298,657 | 4,595.7 | 33,830.2 |
| 10 | 398,976 | 5,106.4 | 43,288.1 |
| 11 | 525,509 | 3,564.9 | 44,267.0 |
| 12 | 637,658 | 3,320.7 | 42,317.7 |
| 13 | 718,901 | 4,261.6 | 43,682.7 |
| 14 | 778,937 | 5,426.1 | 53,019.9 |
| 15 | 865,845 | 5,351.4 | 75,496.8 |
| 16 | 1,044,797 | 4,714.0 | 102,716.6 |
| 17 | 1,282,423 | 4,728.9 | 101,341.9 |
| 18 | 1,470,981 | 4,669.1 | 81,271.4 |
| 19 | 1,596,008 | 5,331.4 | 68,837.7 |
| 20 | 1,700,654 | 6,796.0 | 61,770.9 |
| 21 | 1,800,426 | 7,567.3 | 40,102.4 |
| 22 | 1,841,961 | 8,732.4 | 25,874.7 |

## Checks

- In-stock hours changed: 0 (must be 0).
- Estimates below observed sales: 0 (must be 0).
- Hours checked: 40,407,570. **PASSED**.
- Eval read: False (cube built from train-only ana_* views (rec_* SQL); dates end 2024-06-25 <= train end 2024-06-25; a poisoned-eval test requires identical output).

## Limits

- Real 80% ranges covered about 66% on Tune Check C (method 3: 65.7%), not 80%: treat the ranges as too narrow on real stockout days.
- Demand lost inside the run-out hour is not included (its estimate failed; ADR 0003).
- Shoppers may buy substitutes, so unmet demand for one item is not all lost sales.

Outputs: data/recovered/c374e85975c82816c495acfa904cc55ab14a47d3/recovered_hourly.parquet, data/recovered/c374e85975c82816c495acfa904cc55ab14a47d3/recovered_daily.parquet. Run time 158.0 s; peak RSS 3,231 MB.
