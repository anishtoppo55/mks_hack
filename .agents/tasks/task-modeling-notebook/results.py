RESULTS = {
    "title": """# 05 Modeling

**Goal:** choose and test the forecasting method for monthly unconstrained demand per `Date`, `SKU_ID` and `Region` over a 19-month horizon. Every choice is taken on a rolling-origin backtest that copies the real situation: the model only sees data up to the forecast origin and is scored on the 19 months after it. The chosen model is then trained on all data up to 2026-10, adjusted with business rules and written out as the submission with P10 / P50 / P90.

**Inputs:**

- `data/processed/features_train.parquet` (1,040,076 rows, 22 origins) and `features_test.parquet` (58,219 rows) from 04_features
- `data/processed/features_pc_uplift.parquet` (history columns with `Possible_Constraint` cells at x1.28, for experiment (a))
- `data/processed/clean_monthly.parquet` (history for Croston, SBA and TSB and the trend ratio) and `sku_master_clean.parquet`
- `reports/features/feature_dictionary.csv` (feature groups)
- `data/processed/cold_start_base.csv` and `reports/eda/launch_curves.csv` (cold-start bases and launch ramps)
- `student_data/test.csv`, `sample_submission.csv` (row order and format) and `inventory_stockouts.csv` (back-order check)

**Outputs:**

| File | Content |
|---|---|
| `reports/modeling/backtest_metrics.csv` | WAPE, bias, actual, forecast and rows per model, fold (4 origins, `pooled_backtest`, `pooled_all`), level and group |
| `reports/modeling/experiments.csv` | every experiment variant with its WAPE, bias and decision |
| `reports/modeling/gbm_fits.csv` | one line per LightGBM fit (fold, objective, features, rows, seconds) |
| `data/processed/backtest_predictions.parquet` | the 226,104 scored rows with keys, `y`, groups and every model forecast (float32) |
| `outputs/submission.csv` | the 58,219 forecast rows in `test.csv` order: `Date` (YYYY-MM), `SKU_ID`, `Region`, `Units_Sold_Forecast` (integers) |
| `outputs/forecast_quantiles.csv` | the same rows with `Product_Family`, `Customer_Name`, `Sales_Channel` and integer `P10`, `P50`, `P90` (`P50` equals the submission) |

**How to read:** section 2 defines the folds and the metric, section 3 sets the baseline bars, section 4 tests the intermittent-demand methods, section 5 picks the LightGBM objective and rounds, section 6 runs the experiments (a) to (i), each closed by a **Decision:** line, and sections 7 and 8 break the final candidate down and save the tables. Section 9 trains the final model on all data up to 2026-10 and forecasts the test window, section 10 applies the business rules (EOL, cold start, predecessor taper, Orion shutdown, dormant series, back-orders), section 11 adds P10 and P90 from the backtest errors, section 12 rounds to whole units and checks that the totals add up, section 13 writes the submission and plots the forecast, and section 14 prints a summary of the run. Every code cell has a **Purpose:** (what and why) and a **Result:**. In sections 1 to 8 the Result notes quote the development run of these cells (with `RUN_EXPERIMENTS = True`, 25.5 minutes). Sections 9 onward have not been run yet, so their notes say "Not run yet" and list what to check when you run them. The main number is the **pooled WAPE** over the scored rows of the backtest folds; lower is better. Bias is (forecast - actual) / actual, so a negative bias means under-forecasting.

**How to run and iterate:** run the notebook from `notebooks/` in Jupyter (Kernel, Restart and Run All) or from the command line with `cd notebooks && MPLCONFIGDIR=/tmp/mpl IPYTHONDIR=/tmp/ipy ../venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 --ExecutePreprocessor.kernel_name=python3 05_modeling.ipynb`. With `RUN_EXPERIMENTS = True` (26 LightGBM fits) expect about 30 minutes; with `False` (5 fits) about 8 to 10 minutes. The kernel needs about 2 GB of memory at its peak. To iterate, edit the run options cell after the setup: `RUN_EXPERIMENTS` (skip the slow comparisons once the decisions are settled), `DEFAULT_OBJ` and `DEFAULT_ROUNDS`, `EXTRA_PARAMS` (LightGBM parameters for every fit, so the backtest tables show the effect), `FINAL_ROUNDS`, `COLD_BASE`, `ORION_FACTOR`, `PRED_TAPER_FACTOR`, `QUANTILE_LEVELS`, `QUANTILE_BINS` and `QUANTILE_FIT`. The section 14 summary prints the backtest WAPE of the run next to the settings, so two runs are easy to compare.""",

    "setup": """lightgbm 4.7.0, numpy 2.2.6 and pandas 2.3.3 load. Backtest folds 2023-03, 2023-09 and 2024-03; holdout fold 2025-03.""",

    "load": """`features_train` has 1,040,076 rows x 94 columns (301 MB in memory) over 22 origins 2021-06 to 2026-09, and `features_test` 58,219 rows x 89 columns at origin 2026-10. The dtypes are 60 float32, 23 int8, 9 category and 2 dates, with no float64 column. The model uses 85 features, 8 of them categorical (`Product_Family`, `Business_Unit`, `Size_Class`, `Powertrain_Application`, `Sales_Channel`, `Customer_Name`, `SB_Class_24`, `Region`).""",

    "harness": """The four folds score 55,210, 56,343, 56,937 and 57,614 rows (2.58M, 2.69M, 2.74M and 2.69M units). Between 217 and 460 rows per origin are excluded because `w_train = 0` or `y` is unknown. The training sets grow from 217,222 rows (7 origins, fold 2023-03) to 661,752 rows (15 origins, holdout 2025-03), and the last training date always equals the fold origin; the leakage assert passed. In total 226,104 rows (10,696,865 units) are scored, 168,490 of them in the three backtest folds.""",

    "baselines": """Seasonal naive reaches a pooled backtest WAPE of **0.3890** (folds 0.4037, 0.3944, 0.3698; holdout 0.3721). The 12-month mean is much weaker at **0.5112** (holdout 0.5094). Both under-forecast by about 8.7% on the backtest folds and over-forecast by about 4.1% on the holdout, so demand grew less after 2025-03 than before. Seasonal naive wins in every horizon bucket (0.375 to 0.393 against 0.478 to 0.523) and in every family. Its fallback is needed on 12,956 rows where the same month last year is unknown, and 4,695 of them (new series) have no 12-month mean either, so they get 0.""",

    "concl_baselines": """**Decision:** the bars to beat are seasonal naive (pooled backtest WAPE 0.3890, all four folds 0.3848) and the 12-month mean (0.5112, all folds 0.5107). Seasonal naive is the stronger reference, which already shows that most series have a stable calendar pattern.""",

    "intermittent": """All three methods score a WAPE of about 1.0 on the intermittent and lumpy rows: pooled backtest Croston 1.0035, SBA 0.9923 and TSB 0.9991, against 0.3836 for seasonal naive. The seasonal variant is slightly better than the flat one for every method (by about 0.01), and the chosen settings are Croston alpha 0.2, SBA alpha 0.3 and TSB alpha 0.1, all seasonal. The grid took 0.9 s. This is a real result and not a coding error. The forecast level is right (mean actual 48.6 units, mean TSB forecast 43.1; Croston bias -0.084), but only 50.6% of these target months have an order. A flat forecast of the right level then gives a WAPE close to 2 x (1 - 0.51) = 0.99, as the printed line shows. The order months are not random: whether a month has an order matches the same month a year earlier on 99.4% of the rows. These series order on a fixed calendar, which seasonal naive copies and a flat method cannot. The erratic side table tells the same story the other way round: there flat methods (0.375 to 0.386) beat seasonal naive (0.562).""",

    "concl_intermittent": """**Decision:** Croston, SBA and TSB are kept as candidates for the per-class test (h) with alpha 0.2, 0.3 and 0.1 (seasonal), but they are not expected to win: on the intermittent and lumpy rows they score 0.99 to 1.00 against 0.3836 for seasonal naive. The intermittent series in this data have regular, calendar-bound order months, so the timing must come from history features such as `y_same_month`, which the GBM has.""",

    "gbm_objectives": """All three objectives beat seasonal naive (0.3890) by a wide margin. **Poisson** is best with a pooled backtest WAPE of **0.2922** at 300 rounds (bias -0.0562; folds 0.3045, 0.2947, 0.2780). Tweedie is best early (0.2926 at 100 rounds) but gets slightly worse with more rounds (0.2939 at 300). L2 on log1p is clearly worse (0.2988 at 250 rounds) and under-forecasts by 12%, the usual bias of a back-transformed log model. Poisson still improves slightly between 250 and 300 rounds (0.2923 to 0.2922), so more rounds would add very little. The 9 fits took about 525 s. The chart shows the three curves.""",

    "concl_objective": """**Decision:** objective Poisson with 300 rounds (pooled backtest WAPE 0.2922 vs 0.2926 for the best Tweedie setting and 0.2987 for L2 on log1p), learning rate 0.1, 63 leaves, min 200 rows per leaf, feature and bagging fraction 0.8, L2 penalty 1, 127 bins, seed 0, 8 threads in deterministic mode. The gap between Poisson and Tweedie (0.0004) is small, so either would do; Poisson is kept because it wins and needs no extra parameter.""",

    "gbm_holdout": """On the holdout fold the GBM scores **0.2940** against 0.3721 for seasonal naive and 0.5094 for the 12-month mean, close to its backtest level (0.2922), so the choice holds on unseen data. Pooled over all four folds the GBM reaches 0.2926 vs 0.3848. The GBM bias is smaller than the baselines' on the backtest folds (-0.0562 vs -0.087) but larger on the holdout (+0.0649 vs +0.042). Three features carry 85% of the gain: `y_same_month_mean2` (0.548), `nz_mean_12` (0.213) and `y_same_month` (0.088), all calendar-month and level features. The next ones (`Powertrain_Application`, `Product_Family`, `family_lead_macro`, `series_age`, `Customer_Name`) hold about 1% each. The holdout fit used 661,752 rows and took about 106 s; 8 features have zero gain.""",

    "exp_setup": """(a) The x1.28 uplift scores a pooled backtest WAPE of 0.2923 against 0.2922 for the default mask (difference +0.0001), and its bias moves from -0.0562 to -0.0616. On the Electrical Assemblies rows, where the `Possible_Constraint` cells are, both score 0.3091, but the uplift under-forecasts more (bias -0.0952 vs -0.0784). The three fits took about 184 s.""",

    "concl_exp_a": """**Decision:** keep the mask (default). The x1.28 uplift does not lower WAPE (0.2923 vs 0.2922, +0.0001 overall; 0.3091 for both on Electrical Assemblies) and makes the bias worse, so the `Possible_Constraint` cells stay hidden as in 04.""",

    "exp_macro": """Dropping all macro features raises the pooled backtest WAPE from 0.2922 to **0.2952** (+0.0031), with the largest losses in Hydraulic Systems (0.2956 to 0.3090), Electrical Assemblies (0.3091 to 0.3180) and Brake & Safety Systems (0.2889 to 0.2970). Thermal Management and Chassis & Structural are slightly better without macro (0.2859 and 0.2928). Dropping only the per-family lead gives 0.2925 (+0.0003): better for Brake & Safety (0.2864) and Powertrain (0.2803), worse for Electrical Assemblies (0.3136) and Hydraulic Systems (0.3012). The 6 fits took about 347 s.""",

    "concl_exp_b": """**Decision:** keep all 13 macro features, including the per-family lead. Without macro the WAPE rises by 0.0031 (0.2952 vs 0.2922). Without the lead it rises by 0.0003 (0.2925), which is below the 0.001 margin, so the lead neither clearly helps nor hurts inside the folds. It is kept because it is the default and the model with it is not worse. Its test-window values are projections, which is a risk for the pipeline step.""",

    "exp_year": """With `year` the pooled backtest WAPE is 0.2921 against 0.2922 without it (-0.0001); it helps a little in the first 6 months (1-3: 0.2746 vs 0.2752) and not at all after 7 months (13-19: 0.3033 vs 0.3031). The 3 fits took about 180 s.""",

    "concl_exp_c": """**Decision:** drop `year`, as decided in 04. The gain is 0.0001 (0.2921 vs 0.2922), well inside the 0.001 margin, and at the test origin the years 2027 and 2028 never occur in training, so a split on `year` could only reuse the 2026 level.""",

    "exp_ramadan": """On Middle East & Africa rows (28,506 backtest rows) the model with `ramadan_share` scores 0.3673 and without it 0.3679 (+0.0006). The effect is concentrated in the 2,499 MEA rows where Ramadan covers more than 30% of the month: WAPE 0.3794 with the feature vs 0.3997 without. On these rows the bias is -0.0364 with the feature and +0.0311 without, so the feature lowers the forecast in Ramadan months as it should. Over all rows the two are equal (0.2922 vs 0.2923). The 3 fits took about 174 s.""",

    "concl_exp_d": """**Decision:** keep `ramadan_share` (default). On all MEA rows the gain is 0.0006 (0.3673 vs 0.3679), below the margin, but on the Ramadan months themselves WAPE drops from 0.3997 to 0.3794 and the over-forecast disappears. The test window has Ramadan in 2027-02/03 and 2028-01/02, so the feature matters there.""",

    "exp_trend": """The Chassis & Structural ICE trend ratio is 0.963, 1.2 (clipped), 0.987 and 0.896 at the four origins, so the group does not shrink steadily. Around 2023-09 it even grew by more than 20% like for like. On its 1,641 backtest rows the GBM alone scores 0.2827 (bias +0.0118). The full trend raises WAPE to 0.3044 and the half trend to 0.2903, because the 1.2 ratio at 2023-09 pushes the forecast up. On the holdout, where the ratio is 0.896, the half trend is slightly better (0.2946 vs 0.2956) and the full trend worse (0.2995). Across all family x powertrain groups the trend factor helps only the EV groups, which the GBM under-forecasts by about 15% to 25% (for example Thermal Management EV 0.3728 to 0.3421 and Precision Machined Parts EV 0.3755 to 0.3390). It hurts every large Universal group.""",

    "concl_exp_e": """**Decision:** no trend term for Chassis & Structural ICE. Both variants raise the backtest WAPE (full 0.3044, half 0.2903 vs 0.2827), and the holdout gain of the half trend is 0.0010 only. The GBM is already almost unbiased on this group (+0.0118). The side table shows a different issue: EV groups are under-forecast by 15% to 25%. This was not one of the handed-over experiments and is left as a note for FEAT-003 and the pipeline step.""",

    "gbm_final": """No experiment from (a) to (e) changed the default, so no refit was needed and `f_gbm_final` equals `f_gbm`. The configuration is Poisson, 300 rounds, the parameters above, mask (no uplift), no trend and 85 features, with only `year` dropped from the 04 list. The pooled backtest WAPE stays 0.2922 (holdout 0.2940, all folds 0.2926).""",

    "exp_dormant": """`too_few_orders` has 852 backtest rows with 27,056 units (132 holdout rows). The model scores a WAPE of **0.7776** there (bias -0.1190) against 1.0 for a zero forecast, and the holdout confirms this (0.8184 vs 1.0). As stated, no scored fold row is dormant; `dormant = 1` occurs at origins 2021-06 to 2022-09 (19 to 57 rows each) and 2025-09 to 2026-09 (13 to 64 rows each). On the 158 dormant rows of 16 series at the origins 2025-09 to 2026-09 the actual demand is **0 units**, while the holdout model forecasts 9,134 units. The zero forecast is therefore exact and the model forecast has an absolute error of 9,134 units.""",

    "concl_exp_f": """**Decision:** use the model forecast for `too_few_orders` series (WAPE 0.7776 vs 1.0 for zeros; holdout 0.8184 vs 1.0), and a zero forecast for dormant series (on 158 dormant rows with 0 actual units the model forecast 9,134 units, the zero rule 0). At the test origin the dormant rule covers the 16 dormant test series.""",

    "exp_negative": """The 472 scored `Was_Negative` cells (349 in the backtest folds) hold 25,215 units, 0.24% of the scored units. Excluding them from scoring leaves the pooled backtest WAPE at 0.2922 (change below 0.0001), and the GBM scores 0.2926 on these cells, the same as elsewhere. For THM-044 Latin America no training row targets 2021-03 (the first origin is 2021-06), and its history features hide the one-off order at the origins 2021-06 to 2023-02 (133 rows). Its 76 scored rows have a WAPE of 0.5023 and a bias of -0.1203 at a mean demand of 48.7 units.""",

    "concl_exp_g": """**Decision:** keep the 02_cleaning choices: `Was_Negative` cells as `abs` and the THM-044 one-off order excluded. Masking the negative cells changes the backtest WAPE by less than 0.0001, and no scored target is the one-off month, so a cap variant (which would need a rebuild of the 04 tables) cannot change the backtest.""",

    "exp_class": """Intermittent series (38,685 backtest rows, 1.92M units): GBM **0.3019**, Croston 1.0055, SBA 0.9944, TSB 1.0011, and a 50/50 blend of GBM and SBA 0.5892. Holdout: GBM 0.2937, blend 0.5605. Lumpy series (1,982 rows, 69,660 units): GBM **0.3747**, Croston 0.9496, SBA 0.9363, TSB 0.9430, blend 0.5902. Holdout: GBM 0.3311, TSB 0.9626. Any weight on a flat method doubles the error, because it spreads the volume over the months without orders.""",

    "concl_exp_h": """**Decision:** the GBM for every class, including intermittent (0.3019 vs 0.9944 for the best flat method, SBA) and lumpy (0.3747 vs 0.9363). Croston, SBA and TSB are not used in the final forecast. These series order in fixed calendar months, and the GBM learns this from `y_same_month` and the cycle-phase features.""",

    "final_candidate": """(i) Rounding the final candidate to integers lowers the pooled backtest WAPE from 0.2922 to **0.2918** (-0.00039) and moves the bias from -0.0562 to -0.0566. 28,629 rows (12.7%) have a forecast below 0.5 and become 0; their actual demand is only 10,526 units in total. The summary table confirms the ranking on every fold: the final candidate scores 0.3045, 0.2947, 0.2780 and 0.2940 (rounded 0.3041, 0.2943, 0.2776, 0.2936). Seasonal naive scores 0.4037, 0.3944, 0.3698 and 0.3721, and Croston, SBA and TSB on all rows 0.49 to 0.52.""",

    "concl_final": """**Decision:** the final backtest candidate is the global Poisson GBM (300 rounds, 85 features, mask, no trend), with zeros for dormant series and plain rounding to integers. Its pooled backtest WAPE is **0.2918** (unrounded 0.2922, holdout 0.2936), which beats seasonal naive (0.3890) by 0.097 and the 12-month mean (0.5112) by 0.219. Rounding helps a little (-0.00039) and is required anyway.""",

    "breakdown": """The final candidate beats both baselines in every family (0.2818 to 0.3185 vs seasonal naive 0.3691 to 0.4257), every region (0.2610 for North America to 0.3672 for Middle East & Africa), every horizon bucket (0.2703 for 1-3 to 0.3034 for 13-19), every `SB_Class_24` class, every single horizon `h` (0.2643 at h = 1 to 0.3164 at h = 16) and every customer. The weakest groups are `too_few_orders` (0.7847) and `no_history` (0.6497, the new series the model has never seen); both are still better than the baselines (0.93 to 1.0). The only place where the winner loses is the **bias on the holdout fold**: +0.0649 against +0.0407 for the best baseline, while on the three backtest folds its absolute bias is smaller (0.046 to 0.076 vs 0.085 to 0.086). The bias also turns negative at long horizons (-0.0595 for 13-19 vs +0.0074 for 1-3).""",

    "charts": """The first chart shows the GBM and the final candidate well below the baselines at every horizon, rising slowly from 0.26 at h = 1 to about 0.30 to 0.32 after h = 9. Seasonal naive stays flat near 0.38 and the 12-month mean and TSB near 0.50. The family chart shows the same order in all seven families, with Electrical Assemblies the hardest (0.3185). On the holdout the actual monthly total moves between 121,018 and 163,631 units and the final forecast between 131,469 and 172,725. The forecast follows the seasonal shape but sits above the actuals in all 19 months, by 0.8% in 2025-05 up to 11.9% in 2026-01 (the +6.5% holdout bias). The largest miss is 15,175 units in 2026-01.""",

    "save_backtest": """`backtest_metrics.csv` has 2,838 rows for 12 models at 6 levels (overall, family, region, h, horizon bucket, class), `experiments.csv` 31 rows for 12 experiments, and `gbm_fits.csv` 25 LightGBM fits taking about 1,515 s in total (37 to 106 s per fit). `backtest_predictions.parquet` has 226,104 rows x 26 columns (11.61 MB). The re-check of the pooled final WAPE from the saved file passed. The notebook ran for about 25.5 minutes up to this cell.""",

    "concl_backtest": """**Decision:** the backtest phase hands this configuration to the final fit:

| Setting | Value | Evidence (pooled backtest WAPE) |
|---|---|---|
| Model | global LightGBM, direct multi-horizon, `h` as a feature | 0.2922 vs seasonal naive 0.3890 and 12-month mean 0.5112 |
| Objective and rounds | Poisson, 300 rounds | Tweedie 0.2926 (100 rounds), L2 on log1p 0.2987 |
| Parameters | learning rate 0.1, 63 leaves, min 200 rows per leaf, feature and bagging fraction 0.8 (bagging every round), L2 1, 127 bins, seed 0, 8 threads, `deterministic=True`, `force_col_wise=True` | fixed |
| Features | 85: the 04 list without `year`, plus `h` and `Region` | `year` on 0.2921 (gain below margin) |
| `Possible_Constraint` | mask (`y`, `w_train`) | uplift 0.2923 |
| Macro | all 13 including the family lead | no macro 0.2952, no lead 0.2925 |
| `ramadan_share` | on | MEA 0.3673 vs 0.3679; Ramadan months 0.3794 vs 0.3997 |
| Chassis & Structural ICE trend | none | 0.2827 vs 0.2903 (half) and 0.3044 (full) |
| Intermittent and lumpy | GBM | Croston, SBA, TSB 0.94 to 1.01 |
| Zero rules | dormant series 0; `too_few_orders` from the model | 9,134 units of error removed; 0.7776 vs 1.0 |
| Output | rounded to integers | 0.2918 vs 0.2922 |

Holdout check (2025-03): 0.2936 for the rounded final candidate vs 0.3721 for seasonal naive. Points to watch: the over-forecast on the holdout (+6.5%), the under-forecast of EV groups (15% to 25%) and the weak `no_history` rows (0.65), which the cold-start rule should handle.""",

    "run_options": """Not run yet. When you run it, check that the printed dictionary shows the settings you intended (by default `RUN_EXPERIMENTS = True`, Poisson with 300 rounds as the fallback defaults, no `EXTRA_PARAMS`, `None` for the cold-start base, the Orion factor and the taper factor, quantile levels 0.1 / 0.5 / 0.9 with 5 size bins fitted on the backtest folds, and the two output paths under `../outputs/`). An assert error here means a setting has a value the notebook does not know.""",

    "final_fit": """Not run yet. When you run it, check that the final fit reports 22 training origins with the last training date 2026-10 and about 1.03 million training rows (all rows with `w_train = 1` and known `y`), 85 features and 300 rounds with the default settings. The fit should take roughly 1.5 times the holdout fit of section 5, because it has about 1.5 times as many rows. Expect 58,219 test rows of 3,068 series. The model forecast per month for 2027 should sit near the 2025 and 2026 actual levels; a jump of more than about 10% against the last full year is worth a look before you submit. The top features should be the same calendar-month and level features as in the holdout model (`y_same_month_mean2`, `nz_mean_12`, `y_same_month`).""",

    "adj_eol": """Not run yet. When you run it, check that the table lists `PTC-005`, `PMP-003` and `THM-001` with first months 2027-06, 2027-09 and 2028-01 and 156 rows in total, and that the printed line shows 156 rows set from the model's units to 0. A different row count stops the cell with an assert.""",

    "cold_lopo": """Not run yet. When you run it, check that the two asserts pass (the ramp and the predecessor ratios equal the 04 values in `cold_start_base.csv`), and read the pooled table: `oracle` gives the floor that a perfect base would reach with the averaged ramp, and the three real bases should be close to it. `base_plain` should over-forecast (positive bias), because the predecessor level at 2026-10 is higher than its level just before launch in the historical pairs. The printed choice line names the base used.""",

    "concl_cold": """**Decision:** the cold-start base is the one with the lowest leave-one-pair-out WAPE if it beats the 04 default `base_taper` by more than 0.01, otherwise `base_taper`; the line above prints which one was used. The choice rests on 6 pairs and 3 windows, so treat the ranking as a weak signal. The ramp is shared by all three launches; the GBM line shows how the model alone does on new series in the backtest.""",

    "adj_cold": """Not run yet. When you run it, check that the table has 3 launches: `PMP-020` with 4 series and 48 rows from 2027-06, `PTC-029` with 3 series and 45 rows from 2027-03 and `THM-012` with 3 series and 24 rows from 2027-10 (117 rows in total), and that the printed line shows 117 rows of 10 series. `rule_units` should be of the order of `base` x the number of months x the average ramp (the average ramp is 0.44 in months 1 to 3, 0.92 in months 4 to 6, 1.19 in months 7 to 12 and 1.41 in months 13 to 24); a GBM total far below the rule is the reason for this rule.""",

    "pred_taper": """Not run yet. When you run it, check that the backtest line compares the model and the historical taper on the run-out rows of the three backtest folds (about a hundred rows) and that the test table has 54 rows over the 3 predecessors. The model's implied ratio should be well below 1 if it learned the run-out; a ratio near 1 means it did not, and the rule (or a `PRED_TAPER_FACTOR`) should take over. In the hand-over tables the `total` row should stay near the predecessor level through the launch months and fall to the successor alone after the EOL; a total that jumps at launch or drops to 0 means the taper or the cold-start level is off.""",

    "adj_orion": """Not run yet. When you run it, check that two folds are used for the calibration (2023-03 and 2023-09, the folds trained before the strike), that the strike rows have a much lower actual / forecast ratio than the other months of the same series, and that the printed line shows 124 rows of 62 series multiplied by the factor. The monthly table should show 2027-07 and 2027-08 reduced and the months around them unchanged.""",

    "concl_orion": """**Decision:** the Orion shutdown is applied as an explicit multiplier on the 124 Orion Driveline North America rows in 2027-07 and 2027-08, calibrated on the Nexon strike (customer-level stop of the same length, measured against backtest models that had never seen it). This is a judgement: a planned retooling is announced in advance and may be partly pre-built or caught up, which a strike is not. Set `ORION_FACTOR` in the run options to test another value; no catch-up is added after the shutdown.""",

    "adj_dormant": """Not run yet. When you run it, check that 304 rows of 16 dormant series are found and, with the zero rule kept in (f), set to 0, and that there are 0 `too_few_orders` test rows.""",

    "adj_backorders": """Not run yet. When you run it, check that the table has the 16 back-ordered series of 2026-10 (178 units), that their 2026-11 forecast is close to their 12-month mean and not 178 units higher, that the price changes are printed for 2027-01 (0.045) and 2028-01 (0.04) with 0 `price_announce_large` and `prebuy` rows, and that the adjustments table lists EOL, cold start, Orion, dormant and the back-order check.""",

    "quantiles": """Not run yet. When you run it, check the calibration table first: on the holdout the share of actuals below P10 should be near 10% and below P90 near 90% in every horizon bucket. The development backtest over-forecast the holdout by about 6.5%, so expect the actuals to sit low in the band: somewhat more than 10% below P10 and more than 90% below P90. A gap of more than about 5 points suggests trying `QUANTILE_FIT = "all"` or more bins. The ratio table should have lower ratios below 1 and upper ratios above 1, with the widest spread in the smallest size bin. The file line should report 58,219 rows and totals with P10 < P50 < P90.""",

    "hierarchy": """Not run yet. When you run it, check that rounding changes the total by much less than 1% (in the backtest rounding moved the bias by 0.0004), that the 2027 forecast per family and region is within a plausible distance of 2025 (the rounded final candidate had a bias of -5.7% pooled over the backtest folds and +6.5% on the holdout), and that the bottom-up line reports that all totals add up.""",

    "submission": """Not run yet. When you run it, check that the file line reports 58,219 rows with the columns `Date`, `SKU_ID`, `Region`, `Units_Sold_Forecast`, and that the first rows show `2026-11`, `BSS-001`, `North America` as in `sample_submission.csv`. Every assert in this cell is a submission rule; an assert error means the file would be rejected or wrong.""",

    "forecast_charts": """Not run yet. When you run it, check that the forecast continues the seasonal pattern of the history without a step at 2026-11, that 2027-07 and 2027-08 show the summer dip (and the Orion shutdown on top), and that no family jumps or falls at the origin. The printed line compares the last 12 months of history with the first 12 forecast months.""",

    "final_summary": """Not run yet. When you run it, this cell gives the numbers of your run in one place: the configuration, the backtest WAPE of the rounded final candidate against seasonal naive (0.2918 against 0.3890 pooled over the backtest folds in the development run), the adjustments table, the holdout calibration, the forecast totals per year and the output files (58,219 rows each for the submission and the quantile file). Keep this output when you compare runs.""",

    "summary": """## Summary for the pipeline step

**Model (from the development run of sections 1 to 8, `RUN_EXPERIMENTS = True`):** one global LightGBM on the direct multi-horizon design (`h` as a feature), Poisson objective, 300 rounds, learning rate 0.1, 63 leaves, min 200 rows per leaf, feature and bagging fraction 0.8, L2 1, 127 bins, seed 0, 8 threads, deterministic. 85 features (the 04 list without `year`, plus `h` and `Region`), `Possible_Constraint` masked, all macro features, `ramadan_share` on, no trend term, the GBM for every intermittency class, zeros for dormant series and plain rounding.

| Backtest (pooled WAPE) | Backtest folds 2023-03, 2023-09, 2024-03 | Holdout 2025-03 |
|---|---|---|
| Final candidate, rounded | 0.2918 (bias -0.057) | 0.2936 (bias +0.065) |
| Seasonal naive | 0.3890 | 0.3721 |
| 12-month mean | 0.5112 | 0.5094 |
| Croston, SBA, TSB (intermittent and lumpy rows) | 0.99 to 1.00 | |

**Final forecast (sections 9 to 13):** the model is trained on all rows up to 2026-10 and forecasts the 58,219 test rows. Rules applied after the model, in this order:

1. EOL: the 156 rows after the EOL of `PTC-005`, `PMP-003` and `THM-001` are 0.
2. Cold start: the 10 new series of `PMP-020`, `PTC-029` and `THM-012` get ramp x base x `cold_split_share`. The ramp is the mean curve of the 6 historical pairs, and the base is chosen by leave-one-pair-out (`COLD_BASE`).
3. Predecessor run-out: the 54 predecessor rows between launch and EOL keep the model forecast unless the historical taper ratio x 12-month mean is better by more than 0.01 WAPE on the backtest run-out rows (`PRED_TAPER_FACTOR` forces a factor).
4. Orion Driveline North America 2027-07/08: the 124 rows are multiplied by a factor calibrated on the 2023 Nexon strike (`ORION_FACTOR` overrides it).
5. Dormant series: the 304 rows of 16 series are 0.
6. Back-orders: the 178 back-ordered units of 2026-10 are not added to 2026-11. The price increases of 2027-01 and 2028-01 enter through `price_change_pct`, with no pre-buy bump.

**Quantiles:** P50 is the adjusted point forecast. P10 and P90 are P50 times the 10% and 90% quantiles of actual / forecast in the backtest folds, per horizon bucket and forecast-size bin. They are checked for calibration and pinball loss on the holdout. The band is per row, so sums of P10 and P90 over many rows overstate the uncertainty of a total.

**Outputs:** `outputs/submission.csv` (58,219 rows, `test.csv` order, integers) and `outputs/forecast_quantiles.csv` (P10 / P50 / P90 integers, P50 equal to the submission), plus the backtest tables of section 8.

**Numbers that appear only after you run the notebook:** the final fit size and time, the forecast totals, the chosen cold-start base, the Orion factor, the quantile calibration and every number printed in sections 9 to 14. Section 14 prints them all in one place.

**Open risks for the pipeline step:** the over-forecast on the holdout (+6.5%), the under-forecast of EV family x powertrain groups (15% to 25% in the backtest), the cold-start ramp built on only 6 pairs, the Orion factor taken from a different kind of event, the macro feature values in the test window (projections), and the interval method, which treats rows as independent and is not reconciled for totals.""",
}
