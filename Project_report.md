# Celeris Automobili Industrial: project report

This report explains how the forecast was built: the data audit, data cleaning and anomalies, the exploratory
analysis, feature engineering, modelling, the pipeline and the dashboard. Every number comes from the files in this
workspace (the notebooks in `notebooks/`, the CSVs in `reports/`, `outputs/runs/run_log.csv` and the local task
records, which are not part of the repository). For setup and launch commands see [README.md](README.md).

## 1. Problem and data

Celeris Automobili Industrial is a fictional tier-1 supplier of automotive and industrial components. It sells about
600 SKUs in 7 product families to OEMs and distributors in 6 regions. Monthly forecasts per SKU and region drive
procurement, production scheduling and inventory. The sales history from 2019-01 to 2026-10 is a raw ERP extract
that covers a pandemic, a chip shortage, an inflation spike, the shift to electric vehicles and the opening of a new
region (Middle East & Africa, 2022-01).

**Target.** Monthly unconstrained demand (`Units_Sold`) per `Date`, `SKU_ID` and `Region` for the 19 months from
2026-11 to 2028-05. That is 58,219 rows of `student_data/test.csv` covering 3,068 series. The forecast window has no
supply limits, so the model learns demand, not constrained shipments (business rule 7). The backtest metrics are:

- WAPE = sum(|actual - forecast|) / sum(actual)
- Bias = (sum(forecast) - sum(actual)) / sum(actual), so a positive bias is an over-forecast

**Raw files** (`student_data/`, read-only):

| File | Rows | Columns | Content |
| --- | --- | --- | --- |
| `train.csv` | 248,248 | 15 | Monthly sales per SKU and region, 2019-01 to 2026-10, not cleaned (48.8 MB) |
| `test.csv` | 58,219 | 10 | Rows to forecast, 2026-11 to 2028-05, clean keys |
| `sku_master.csv` | 601 | 10 | Product master and lifecycle (launch, EOL, replaced SKU) |
| `inventory_stockouts.csv` | 5,830 | 11 | Supply-constrained months: requested, shipped, back-ordered and lost units; known to be incomplete |
| `macro_indicators.csv` | 114 | 11 | 8 economic indicators, 2019-01 to 2028-05 |
| `events_calendar.csv` | 68 | 7 | Known business events, some in the forecast window |
| `sample_submission.csv` | 5 | 4 | Submission format |

**Workstreams** from the problem statement (`problem.md`, `Problem_Statement_Extended.pdf`): 1 Cleaning,
2 Anomalies, 3 Features & drivers, 4 Forecasting and 5 Dashboard, each with Core, Advanced and Expert tiers.

| Step | Notebook | Package stage | Main output |
| --- | --- | --- | --- |
| Data audit | `notebooks/audit.ipynb` | none | `reports/audit/*.csv` |
| Cleaning and anomalies | `notebooks/02_cleaning.ipynb` | `clean` | `clean_monthly.parquet`, `anomaly_register.csv` |
| Exploratory analysis | `notebooks/03_eda.ipynb` | `eda` | `reports/eda/*.csv`, `series_profile.parquet` |
| Feature engineering | `notebooks/04_features.ipynb` | `features` | `features_train.parquet`, `features_test.parquet` |
| Modelling | `notebooks/05_modeling.ipynb` | `model` | `outputs/submission.csv`, `outputs/forecast_quantiles.csv` |

## 2. Data audit

`notebooks/audit.ipynb` checks every input file and changes nothing. It writes 16 tables to `reports/audit/`,
including `dataset_overview.csv` (rows, columns, duplicates and missing cells per file) and `issue_register.csv`
(42 audit counts). The audit and the profiling in `problem.md` (section 6) give the 35 numbered data-quality issues
that the cleaning notebook works through. The `Category` column of `reports/cleaning/cleaning_summary.csv` groups them:

| Category | Issues | Examples |
| --- | --- | --- |
| Data error | 27 | double loads, 6 date formats, label variants, unit and price scale errors, EUR prices stored as USD, wrong fill rates, macro decimal shift |
| Real event | 3 | the +6% price surcharge in 2022-07 to 2022-12 (EV-027), the one-off THM-044 order, stockout months |
| Unknown | 3 | missing units, missing revenue, missing months inside a series |
| Master data error | 2 | wrong business unit of PMP-004, BSS-018 sold before its launch date |

By file: 25 issues in train, 4 in macro, 3 in stockouts, 2 in sku_master and 1 in events.

Main counts from `reports/audit/issue_register.csv` (raw rows unless "dedup" is stated):

| Issue | Count |
| --- | --- |
| Repeated `Record_ID`: extra rows (2,946 exact copies) | 3,682 |
| `Date` not in `YYYY-MM` format | 9,967 |
| `Region` not a clean value / missing | 6,199 / 745 |
| `SKU_ID` not canonical | 3,741 |
| `Units_Sold` missing / `-` | 3,362 / 218 |
| Price about x100 vs the SKU-year median (dedup) | 614 |
| Price +6% in 2022-07 to 2022-12, real surcharge (dedup) | 13,879 |
| Stockout `Fill_Rate_Pct` off by more than 0.15 points | 4,645 |
| Test series with no train history / test rows after EOL | 10 / 156 |

Checks that passed: test has clean labels and unique keys, sku_master SKUs are unique, the stockout `Lost_Units`
formula holds on every row, no SKU sells after its EOL date and the macro file covers every month from 2019-01 to
2028-05.

## 3. Data cleaning and anomalies

`notebooks/02_cleaning.ipynb` turns the raw files into one row per month, SKU and region on a full monthly grid.
`data/processed/clean_monthly.parquet` has 245,537 rows and 34 columns for 3,083 series from 2019-01 to 2026-10.
Every change or flag is written to `data/processed/anomaly_register.csv` (70,954 rows, one per changed or flagged raw
value, with issue number, old value, new value and action). Register rows by category: 45,080 data error, 23,314 real
event, 2,542 unknown and 18 master data error.

**Main steps:**

- **Deduplication.** 3,682 double loads dropped, keeping the latest `Load_Timestamp` (2,946 exact copies, 732 with
  different units, 4 with only the load time different).
- **Dates and labels.** 9,967 dates in other formats parsed to the month start, 30 dates with year 2062 read as 2026,
  246 `Month` values rebuilt from `Date`. SKU, region, channel and customer variants mapped to the clean values of
  `test.csv` (customers by normalising and fuzzy matching).
- **Region recovery by gap matching.** The 737 dedup rows with a missing region are the gaps of the same SKU's region
  series. 722 matched exactly one gap (same SKU, same customer, no row that month), 15 fell back to the SKU + customer
  modal region, and the 1 fallback that landed on an existing key was dropped and logged.
- **Unit, price and currency fixes.** 44 thousands separators, 75 units x100 and 293 units x10; 614 prices in cents,
  385 India rows with price and revenue x10, 498 Europe rows with EUR prices stored as USD in 2022-Q1 and 295 zero
  prices filled from the SKU-year list price. 609 revenues recomputed as units x price.
- **Missing is not zero.** Of 3,544 missing units, 2,545 were rebuilt as revenue / price, 20 came from the stockout
  file and 979 stay missing (`Units_Status = unknown_units`). 946 missing grid months were added with missing units
  (`missing_row`).
- **Unconstrained demand.** `Units_Demand` is the training target. In 5,804 stockout months it is set to
  `Requested_Units`, 1,048 months after a back-order are reduced by the back-ordered units, and 1,925 Electrical
  Assemblies cells in the 2021-03 to 2022-09 chip shortage that are not in the stockout file are flagged
  `Possible_Constraint`.
- **Reference files.** PMP-004 business unit fixed, BSS-018 launch moved to its first sales month, macro duplicates
  averaged, the PMI decimal shift and the 2019 YoY fractions rescaled, 5 macro cells interpolated, and 20 day-precision
  events expanded to month shares.

**Flag columns** in `clean_monthly`: `Region_Recovered`, `Units_Rebuilt`, `Is_ERP_Migration`, `Likely_Zero_Order`,
`Was_Negative`, `Is_Surcharge`, `Is_One_Off_Order`, `Is_Before_Launch`, `Is_Stockout`, `Backorder_Adjusted`,
`Possible_Constraint` and `Is_COVID` (2020-03 to 2020-08).

**Issue, action and rows affected** (`reports/cleaning/cleaning_summary.csv`, dedup rows):

| # | Issue | Rows changed or flagged | Action |
| --- | --- | --- | --- |
| 1 | Duplicate Record_ID | 3,682 | Kept the latest load |
| 2 | Date in a non-standard format | 9,967 | Parsed to month start |
| 3 | Date year 2062 | 30 | Read as 2026 |
| 4 | Month one month ahead of Date | 246 | Rebuilt from Date |
| 5 | SKU_ID variant | 3,683 | Canonicalised to AAA-NNN |
| 6 | Region alias or case variant | 6,117 | Mapped to the clean region |
| 7 | Region missing | 737 | Gap match, then SKU + customer fallback |
| 8 | Sales_Channel variant | 3,683 | Mapped to the clean channel |
| 9 | Customer_Name variant | 2,455 | Exact after normalising, then fuzzy match |
| 10 | Product_Family or Business_Unit missing or wrong | 1,228 | Filled from sku_master |
| 11 | SKU_Description missing or wrong | 982 | Filled from sku_master |
| 12 | Units_Sold missing or '-' | 4,144 | Rebuilt as revenue / price, or left missing and flagged |
| 13 | Units_Sold with thousands separator | 44 | Separator removed |
| 14 | Units_Sold x100 | 75 | Divided by 100 |
| 15 | Units_Sold x10 | 293 | Divided by 10 |
| 16 | Unit price x100 (cents) | 614 | Divided by 100 |
| 17 | Price and revenue x10 (India) | 770 | Divided by 10 |
| 18 | Revenue does not match units x price | 609 | Recomputed |
| 19 | Europe price 10 to 20% low in 2022-Q1 | 996 | USD list price, revenue recomputed |
| 20 | Price 0 with units > 0 | 590 | SKU-year list price, revenue recomputed |
| 21 | Revenue missing | 380 | Left missing (units also missing) |
| 22 | Negative Units_Sold | 982 | abs(), flagged `Was_Negative` |
| 23 | Missing month inside a series | 946 | Grid row added, units missing |
| 24 | Price +6% in 2022-07 to 2022-12 (EV-027) | 14,153 | Kept, flagged `Is_Surcharge` |
| 25 | One-off THM-044 order, Latin America, 2021-03 | 1 | Kept, flagged `Is_One_Off_Order` |
| 26 | Supply-constrained month | 8,777 | Demand = requested, back-orders subtracted, possible constraints flagged |
| 27 | Fill_Rate_Pct does not match its formula | 4,645 | Recomputed |
| 28 | Stockout row without usable train units | 66 | Filled or created from the stockout file |
| 29 | PMP-004 Business_Unit wrong | 1 | Set to the family's business unit |
| 30 | BSS-018 sold before launch | 17 | Flagged; launch moved to first sales month |
| 31 | Macro duplicate month 2022-06 | 2 | Averaged |
| 32 | PMI 4.79 in 2023-05 | 1 | Multiplied by 10 |
| 33 | Auto_Production_YoY_Pct as a fraction in 2019 | 12 | Multiplied by 100 |
| 34 | Missing indicator cell | 5 | Linear interpolation |
| 35 | Event date with day precision or open end | 21 | Month shares; open end set to 2028-05-31 |

Some counts are larger than the issue rows because one issue changes two columns (for example price and revenue).

**Key decisions handed to the next steps:** train on `Units_Demand`, never fill missing units with 0 by default,
keep real events (surcharge, one-off order, COVID) as flags so the model or the backtest can decide, and do not add
the 178 back-ordered units of 2026-10 to the 2026-11 forecast because they are already 2026-10 demand.

## 4. Exploratory analysis

`notebooks/03_eda.ipynb` answers the questions that decide the features and the model tests. Each question ends with
a decision for 04 and 05. Results are in `reports/eda/` (7 CSVs) and `data/processed/series_profile.parquet`.

| Question | Finding | Decision |
| --- | --- | --- |
| Shocks | COVID -44.3% (2020-03 to 06 vs 2019); Electrical Assemblies shipments 36.1% below demand in the chip shortage; 2022-12 +31.7% pre-buy before a price rise, 2023-01 -8.7%; flat at about 1.7 million units a year since 2024 | Mask `Is_COVID` months in training; `prebuy` and `post_prebuy_dip` flags; January price-change feature |
| Seasonality by region | Europe August -50.4%, North America July -35.8%, Asia Pacific February -30.2%, Latin America December -25.9%; Ramadan -9.4% in MEA | Region x month and family x region indices; Ramadan and Lunar New Year shares; shutdown flags |
| Intermittency (Syntetos-Boylan) | Smooth 2,198 series (72.5% of volume), intermittent 744 (24.1%), erratic 102, lumpy 39; 513 intermittent series order on a regular 2 or 3-month cycle; 16 test series dormant | Global GBM with class, ADI, CV2, cycle and phase features; test Croston, SBA and TSB; dormant series at 0 |
| EV vs ICE | EV 0% to 9.9% of demand from 2019 to 2025; ICE -5% to -8% a year over 2019 to 2025, but -4.2% a year over 2023 to 2025 and +2.0% in 2026 | Powertrain and EV index features; no EV growth extrapolation; test a trend term |
| Macro lead/lag | 21 of 56 family x indicator pairs survive: significant without COVID and the same sign in 2021-07 to 2022-12 and in 2023 to 2026; best leaders PMI, new vehicle orders and auto production at lags 2 to 3 | 12-month changes of PMI, orders and auto production at lags 2 and 3, utilisation at lags 0 to 2; per-family lead only from surviving pairs |
| Hidden demand | Lost units 0.69% of demand, 70% in Electrical Assemblies; `Possible_Constraint` cells at 0.78 of the normal level | Mask them in training (default) and test a x1.28 uplift |
| Launch curves | Successor ramp 0.44, 0.92, 1.19 and 1.41 of the predecessor level in months 1 to 3, 4 to 6, 7 to 12 and 13 to 24; predecessor falls to 0.59 before EOL | Cold-start ramp x launch base; predecessor taper; 0 after EOL (156 rows) |

The robustness rule for the macro lags (significant without the COVID months and stable across two later windows)
matters because the raw correlations are dominated by the 2020 drop. Customer switches (23 series), order-cycle
changes (92 of 2,765 series) and structural breaks (MEA ramp in 2022, Helios India +21.4%, Nexon Europe strike
-76.5% in 2023-10/11) became features. The 600 `Likely_Zero_Order` cells (price 0 and revenue 0, the pattern of every
zero-order row) are set to 0 in the target with the flag kept.

## 5. Feature engineering

`notebooks/04_features.ipynb` builds a **direct multi-horizon** design: one row per forecast origin, series and target
month, with the horizon `h` (1 to 19) as a feature. Every demand-history feature is recomputed at each origin from data
up to that origin only.

- **Origins:** 22 quarterly origins from 2021-06 to 2026-09 (`reports/features/origin_summary.csv`), with targets up to
  2026-10. The test origin is 2026-10.
- **Training table:** `features_train.parquet`, 1,040,076 rows x 100 columns (49.6 MB on disk, 326 MB in memory as
  float32, int8 and category). `w_train = 1` on 98.90% of rows; the mask hides unknown targets, the ERP migration,
  COVID months, the THM-044 one-off order and `Possible_Constraint` cells.
- **Test table:** `features_test.parquet`, 58,219 rows x 95 columns in `test.csv` order.
- **Variant table:** `features_pc_uplift.parquet` (155,017 rows) with the history columns recomputed with
  `Possible_Constraint` cells at x1.28, for the uplift experiment.

Columns by group (`reports/features/feature_dictionary.csv`, 100 rows):

| Group | Columns | Examples |
| --- | --- | --- |
| history | 23 | `lag_0` to `lag_11`, rolling means 3/6/12/24, medians, std, max, EWMA, momentum, YoY, totals, series age |
| event | 13 | `ramadan_share`, `orion_na_shutdown`, `prebuy`, `price_change_pct`, `helios_india_line2` |
| macro | 13 | `pmi_d12_lag2`, `nvo_d12_lag3`, `autoprod_yoy_lag2`, `util_d12_lag0`, `ev_index`, `family_lead_macro` |
| lifecycle | 11 | `months_since_launch`, `months_to_eol`, `after_eol`, `pred_taper`, `cold_split_share` |
| intermittency | 9 | `SB_Class_24`, `ADI_24`, `CV2_24`, `zero_share_24`, `Order_Cycle_24`, `dormant`, `phase_on` |
| static | 6 | family, business unit, size class, powertrain, channel, customer |
| seasonal | 6 | `si_region_t`, `si_famreg_t`, `level_si_12`, `y_same_month`, `y_same_month_mean2` |
| group_trend | 6 | `fr_level_12`, `fr_trend_12_24`, `fam_trend_12_24`, `reg_trend_12_24`, `fr_share_12`, `fr_share_change` |
| calendar | 3 | `month`, `quarter`, `year` |
| key | 5 | `Origin`, `Date`, `SKU_ID`, `Region`, `h` |
| target | 5 | `y`, `y_pc_uplift`, `w_train`, `w_train_pc`, `Is_PC_target` |

The model uses **91 features**: the 90 feature columns without `year` (test years 2027 and 2028 never occur in
training), plus `h` and `Region`. The six group-trend features were added in the `r5_level` iteration. They give the
model the 12 over 24-month trend of the series' family x region, family and region and the series' share of its
family x region. At 2026-10 all family and region trends lie between 0.979 and 1.009. Across 623 group-origin pairs
the trend correlates -0.205 with the next 19 months, so groups tend to revert rather than continue.

**Leakage tests** (section 11 of 04 and `tests/test_features.py`):

- For the 2023-03 origin every `y` and `y_hist` value after the origin is replaced by random noise and the 55,670 rows
  are rebuilt. Only `y` and `y_pc_uplift` change; all 98 other columns are identical, including the group trends.
- 450 values (`roll_mean_12`, `months_since_last_order`, `lag_0` for 50 series at 3 origins) recomputed with pandas
  from `clean_monthly` match with 0 mismatches.
- At 2026-10 all 3,083 history series agree with `series_profile.parquet`.
- Training rows have `Origin < Date <= 2026-10` and `h` equal to the month difference; test rows have `h` 1 to 19.

The only inputs that are not origin-safe by construction are the macro lag choice (made on the full history) and the
macro values in the test window, which are projections.

## 6. Modelling

`notebooks/05_modeling.ipynb` chooses the method on a rolling-origin backtest that copies the real situation: for a
fold with origin B the model trains on rows with `Date <= B` and is scored on the 19 months after B.

- **Backtest folds:** 2023-03, 2023-09 and 2024-03 (168,490 scored rows). Choices are made on these folds, pooled.
- **Holdout fold:** 2025-03 (57,614 scored rows), used only to check the choice.

**Baselines.** Seasonal naive (same month last year) has a pooled backtest WAPE of 0.389 (holdout 0.372) and the
12-month mean 0.511 (holdout 0.509). **Croston, SBA and TSB** score about 1.0 on the intermittent and lumpy rows
(Croston 1.0035, SBA 0.9923, TSB 0.9991), because these series order in fixed calendar months that a flat forecast
cannot follow. They are not used in the final forecast.

**Main model.** One global LightGBM on the direct design, 63 leaves, at least 200 rows per leaf, feature and bagging
fraction 0.8, L2 1, 127 bins, seed 0, 8 threads, deterministic mode. The number of rounds is chosen on the backtest
folds from `ROUND_GRID`. Experiments in the baseline run kept the defaults: the `Possible_Constraint` mask (x1.28
uplift 0.2923 vs 0.2922), all 13 macro features (without them 0.2952), `year` off, `ramadan_share` on (Ramadan months
0.3794 vs 0.3997 without it), no Chassis & Structural ICE trend term, the GBM for every intermittency class, zeros for
dormant series (on 158 dormant rows with 0 actual units the model forecast 9,134 units) and plain rounding.

**Iteration table** (`outputs/runs/run_log.csv`, WAPE and bias of the rounded final candidate):

| Run | Change | WAPE backtest | WAPE holdout | Bias backtest | Bias holdout | Minutes |
| --- | --- | --- | --- | --- | --- | --- |
| `baseline` | Poisson, learning rate 0.1, 300 rounds, 85 features, experiments run | 0.2918 | 0.2936 | -5.7% | +6.5% | 24.0 |
| `r2_rounds` | Learning rate 0.03, 1,200 rounds | 0.2911 | 0.2935 | -5.4% | +6.7% | 25.1 |
| `r3_tweedie` | Tweedie, variance power 1.5, 800 rounds | 0.2902 | 0.2913 | -6.7% | +6.6% | 20.1 |
| `r5_level` | r3_tweedie + the 6 group-trend features (91 features) | 0.2893 | 0.2876 | -6.3% | +5.2% | 18.3 |
| `r6_origins` | r5_level with monthly origins (64 origins, 3,035,358 training rows), 1,200 rounds; not adopted | 0.2888 | 0.2876 | -5.7% | +5.7% | 43.4 |

**Why r5_level.** Each step lowered the backtest WAPE, and r5_level has the lowest holdout WAPE (0.28756, against
0.28764 for r6_origins) and the smallest holdout bias of the five runs. `r6_origins` is 0.0005 better on the backtest
folds and equal on the holdout at 4 decimals. That gain is below the 0.001 margin that 05_modeling requires before a
variant replaces the simpler default, while r6_origins needs about three times the training rows and 43.4 instead of
18.3 minutes. It was not adopted and is kept on the git branch `r6-origins`.

**Accuracy vs the baselines** (pooled over all four folds, unrounded final candidate). The final candidate beats both
baselines in every family (0.279 for Brake & Safety Systems to 0.313 for Electrical Assemblies), every region (0.258
for North America to 0.362 for Middle East & Africa), every horizon bucket, every `SB_Class_24` class, every single
horizon and every customer. The weakest classes are `too_few_orders` (0.761) and `no_history` (0.642, new series),
still better than the baselines. WAPE rises with the horizon, from 0.261 at h=1 to 0.313 at h=16.

**Bias analysis.** The sign of the bias flips between the folds. All 6 regions under-forecast in every backtest fold
and over-forecast in the holdout. All 7 families over-forecast in the holdout. In the backtest folds 6 of 7 families
under-forecast pooled; the exception is Powertrain Components (+0.9%), which over-forecasts in 2023-03 and 2024-03.
Seasonal naive, which only copies last year, drifts the same way: -8.7% pooled over the backtest folds (-8.6% to -8.8%
per fold) and +4.2% on the holdout. Demand grew 6% to 8% over its 12-month level after the backtest origins and fell
5% after 2025-03, while the model forecast stayed within 2% of the level. So the cause is market drift after
the origin, not a model error. Bias is near zero at h=1 to 3 (-0.6% pooled backtest, +0.1% holdout) and grows at
13 to 19 months (-10.3% backtest).

**Final fit and business rules.** The model is trained on 1,028,664 rows (22 origins up to 2026-10) with Tweedie
(variance power 1.5), learning rate 0.03 and 800 rounds, in 330 s. The top features by gain are `y_same_month_mean2`
(0.489), `nz_mean_12` (0.216) and `y_same_month` (0.119). Rules applied after the model, in this order:

| Rule | Rows | Setting | Effect |
| --- | --- | --- | --- |
| End of life | 156 rows of PTC-005, PMP-003, THM-001 | 0 after `EOL_Date` | 4,975 units to 0 |
| Cold start | 117 rows of 10 series (PMP-020, PTC-029, THM-012) | ramp x `base_taper` x `cold_split_share`; `COLD_BASE` null, so leave-one-pair-out chose the base (`base_taper` 0.5300, `base_family_norm` 0.5218 is not better by the required 0.01) | 2,973 to 9,304 units |
| Predecessor run-out / taper | 54 rows | `PRED_TAPER_FACTOR` null; the historical taper did not beat the model by 0.01 WAPE, so the model forecast is kept | unchanged |
| Orion NA shutdown 2027-07/08 | 124 rows of 62 series | x 0.191, calibrated on the 2023 Nexon strike (`ORION_FACTOR` null) | 5,833 to 1,115 units |
| Dormant series | 304 rows of 16 series | 0 (no order in the 6 months before 2026-10) | 126 units to 0 |
| Back-orders | 16 series | the 178 back-ordered units of 2026-10 are not added | unchanged |

**P10 / P50 / P90.** P50 is the adjusted point forecast. P10 and P90 are P50 times the 10% and 90% quantiles of
actual / forecast on the three backtest folds, in groups of horizon bucket x 5 forecast-size bins. Rows from a rule get
wider bands from that rule's own errors (cold start from 18 leave-one-pair-out SKU totals, predecessor rows from 108
backtest run-out rows, Orion with an upper bound that assumes no shutdown effect). On the holdout 12.5% of actuals fall
below P10 and 95.0% below P90 (targets 10% and 90%), so the actuals sit low in the band, in line with the holdout
over-forecast.

**Submission.** `outputs/submission.csv` has 58,219 rows in `test.csv` order and 2,885,456 units in total
(md5 `5f03b9b3050d859ce78e06c6ed6dbbd4`). `outputs/forecast_quantiles.csv` has P10 1,790,622, P50 2,885,456 and P90
4,452,638 units. By calendar year the P50 is 300,016 units (2026, 2 months), 1,819,822 (2027) and 765,618 (2028,
5 months). The bands are per row, so a sum of P10 or P90 over many rows overstates the uncertainty of a total.

## 7. Pipeline

The package `celeris_forecast/` holds the notebook logic for repeatable runs. It was ported from the notebook code
cells without charts, and the notebook asserts became runtime checks.

| Module | Role |
| --- | --- |
| `cli.py`, `__main__.py` | `python -m celeris_forecast run` and `quality` commands |
| `config.py`, `io.py` | Paths, stage list, readers and writers |
| `clean.py`, `eda.py`, `features.py`, `model.py` | The four stages (notebooks 02 to 05) |
| `quality.py` | `reports/data_quality.json` and `data_quality_checks.csv` |
| `manifest.py` | `outputs/pipeline_manifest.json` |
| `configs/r5_level.json` | The r5_level run options, fast-mode overrides and LightGBM parameters |

`make pipeline` (`.venv/bin/python -m celeris_forecast run`) runs clean, eda, features and model in order. The main
options are `--stages`, `--from` / `--to`, `--mode full|fast`, `--out-root`, `--inputs-root`, `--config` and
`--run-tag`; [docs/USAGE.md](docs/USAGE.md#options) lists them all. Each run writes `reports/data_quality.json` (raw input checksums,
issues, anomaly counts, table shapes and every runtime check with an overall status) and `outputs/pipeline_manifest.json`
(stages, timings, memory, files written, versions, git commit, headline metrics). Neither file is in the workspace
until `make quality` or a pipeline run creates it.

**Verification results** (from the local task records of the pipeline work):

- The clean, eda and features stages reproduce every table in `data/processed`, `reports/cleaning`, `reports/eda`
  and `reports/features` bit for bit (`tests/test_parity_stages.py`).
- The model stage in fast mode writes `submission.csv` and `forecast_quantiles.csv` byte-identical to the notebook
  code run through `dev_run.py` with `DEV_FAST=1` (`tests/test_parity_model.py`; `dev_run.py` is a local script
  that is not in the repository, so this test is skipped in a fresh clone).
- A fast end-to-end run passed 183 of 183 data-quality checks.
- The full-mode model stage could not be run in the package task, because less than 3 GB of memory was free. The
  user later ran the full model stage and reported that it reproduced the r5_level md5
  `5f03b9b3050d859ce78e06c6ed6dbbd4` exactly; no log of that run is kept in the workspace.

A full run takes about 18 minutes for the model stage (the r5_level notebook run took 18.3 minutes) and about
3 GB of memory should be free. Clean, eda and features together take about 35 seconds. The experiment refits
(`RUN_EXPERIMENTS = True`) are notebook-only; the package raises `NotImplementedError` for them.

**Tests:** `make test` runs 152 fast tests, `make test-slow` the 36 real-data parity tests.

## 8. Dashboard

A local Streamlit app (`dashboard/app.py`) reads only the pipeline output files. It has a training-data part and a
prediction part with shared filters for family, SKU, region, sales channel and customer. It has the 5 required views
(executive overview, data health, demand explorer, anomaly monitor, forecast & accuracy) and 7 optional views
(macro lead/lag, stockouts and lost sales, what-if macro shift, procurement plan from P90, lifecycle, planner
exception list, data download). History and forecast share one timeline with the forecast window shaded. Launch it
with `make dashboard` and open http://localhost:8501 (see [README.md](README.md)).

Limitations: the backtest rows, stockouts and anomaly register have no channel or customer columns, so those filters
go through the series keys; forecast revenue is at 2026 prices; the what-if is a sensitivity estimate outside the
model.

## 9. Limitations and next steps

These are the open risks recorded in the notebooks and task findings:

- **Bias drift.** The model holds the recent level, so it under-forecast the growth after the backtest origins and
  over-forecast the holdout by 5.2%. The 2027 forecast is 8.4% above the 2025 actual demand (1,819,822 vs 1,679,473
  units).
- **EV groups.** The GBM under-forecast EV family x powertrain groups by about 15% to 25% in the backtest; a trend
  factor helped only these groups and was not added.
- **Cold start.** The launch ramp rests on 6 historical pairs; the rule missed the historical SKU totals with a WAPE of
  0.530 in leave-one-pair-out.
- **Orion shutdown.** The x 0.191 factor comes from a strike, a different kind of event; no catch-up is added after it.
- **Macro inputs.** The test-window macro values are projections, and the per-family lead was chosen on the full
  history.
- **Intervals.** The bands treat rows as independent and are not reconciled for totals; the holdout coverage (12.5%
  below P10, 95.0% below P90) shows they sit slightly high.
