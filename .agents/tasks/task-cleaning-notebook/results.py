RESULTS = {
    "imports": "No output. Libraries, paths and the history window (2019-01 to 2026-10) are ready, and `data/processed/` and `reports/cleaning/` exist.",

    "load": "All 6 files loaded: train 248,248 rows x 15 columns, test 58,219 x 10, sku_master 601 x 10, stockouts 5,830 x 11, macro 114 x 11, events 68 x 7. 207 train rows have the region text `NA` and are kept as North America; only the 745 truly empty regions are missing.",

    "issues": "35 issues are defined, numbered as in `problem.md` section 6. `Rows_Before` uses the corrected audit counts where they differ from problem.md (for example 498 Europe low-price rows including 3 with a missing region, 75 units x100 rows and 294 units x10 rows). The categories are 27 data errors, 3 real events (#24, #25, #26), 2 master data errors (#29, #30) and 3 unknown-value issues (#12, #21, #23).",

    "register": "No output. The register helpers are defined. Each register row has the 13 columns File, Record_ID, Date, SKU_ID, Region, Issue_ID, Issue, Category, Column, Old_Value, New_Value, Action and Step.",

    "dates_fn": "No output. The date functions are defined and used in the next cell.",

    "dates_apply": "The raw dates use 7 shapes: `YYYY-MM` 238,281, `YYYY/MM` 1,703, `Mon YYYY` 1,689, `YYYY-MM-DD` 1,672, `Mon-YYYY` 1,659, `MM/YYYY` 1,623 and `MM-YYYY` 1,621. All 9,967 non-standard dates were parsed and logged (issue #2). The 30 year-2062 rows became 2026 (#3) and the `Month` column was rebuilt on 246 rows where it was one month ahead (#4). The 30 `Year` values already said 2026, so no `Year` value changed.",

    "dates_assert": "All checks passed: no unreadable date, range 2019-01-01 to 2026-10-01, 94 distinct months, and `Year`/`Month` agree with `Date` on every row.",

    "dedup_fn": "No output. The duplicate function is defined.",

    "dedup_apply": "248,248 rows became 244,566 (3,682 dropped). Of the dropped rows, 2,946 were exact copies, 732 were older loads with different units and revenue (the later load is kept as the correction) and 4 differed only in `Load_Timestamp`. This matches the audit (736 groups that differ).",

    "dedup_assert": "Passed: every Record_ID is unique and 244,566 rows remain.",

    "labels_fn": "The clean sets are the 6 test regions, the 4 channels (Aftermarket, Direct OEM, Export, Tier-1 Distributor) and the 12 test customers.",

    "customer_map": "220 raw customer names map to the 12 clean customers: 65 match exactly after normalising (case, spaces, ` Inc.`), and 155 typos match by similarity. Every fuzzy match has a similarity of at least 0.952, while the second-best customer never scores above 0.516, so no typo is ambiguous. The printed table lists all 208 raw names that change.",

    "labels_apply_fn": "No output. `standardise_labels` is defined.",

    "master_fn": "One sku_master row changed: `PMP-004` Business_Unit from Power & Drive Systems to Advanced Manufacturing (issue #29). Every family now has exactly one business unit.",

    "labels_apply": "On the 244,566 de-duplicated rows: 3,683 SKU_IDs canonicalised (#5; 3,741 on raw rows), 6,117 regions mapped (#6; 6,199 raw), 3,683 channels mapped (#8; 3,745 raw) and 2,455 customer names mapped (#9; 1,895 by normalising, 560 by fuzzy match; 2,490 raw). From the master, 1,228 missing families (#10) and 982 missing descriptions (#11) were filled. No business unit was missing, and the 524 PMP-004 rows already said Advanced Manufacturing, so once the master was fixed they needed no change. Distinct values: SKU 2,659 to 598, Region 30 to 6, channel 17 to 4, customer 220 to 12.",

    "labels_assert": "All label checks passed. 737 rows still have no region; the next section recovers them.",

    "regions_fn": "No output. The region recovery and the month-expansion helper are defined.",

    "regions_apply": "Of the 737 missing-region rows, 722 matched exactly one gap and got that region. 15 used the SKU + customer fallback: 14 had no gap match and 1 had two. One fallback row landed on a key that already had a row (PMP-007, Europe, 2019-01) and was dropped and logged, so 736 recovered rows remain (Europe 137, India 133, Latin America 133, Asia Pacific 130, North America 113, Middle East & Africa 90). These counts match problem.md exactly (722 / 1 / 14 / 15 / 1). Before recovery there were 1,678 gap months in 1,262 series, and the recovered rows filled 723 of them (the 722 unique matches plus 1 fallback row that landed in a gap). Every missing-region row got a candidate region; only the collision row was dropped.",

    "regions_assert": "Passed: no missing region remains, all regions are clean and no key has two rows. The dropped row (CEL-0144364, 56 units) would have been added to the confirmed row CEL-0144270 (52 units) and made a 108-unit month. The kept series reads 52, 43, 58, 53 for 2019-01 to 2019-04, so 52 is in line with its neighbours.",

    "numbers_parse": "After parsing, 3,544 rows have missing units (3,327 empty plus 217 dashes, dedup), 380 have missing revenue and no price is missing. 44 thousands-separator values were read (#13) and 217 dashes became missing (#12).",

    "price_reference": "4,364 SKU-year reference prices were built. 16 SKU-years have no 2022-H1 price (the 16 SKUs launched in 2022-H2), so their base is the H2 median divided by 1.06. Every row got a `List_Price_USD`.",

    "classify": "The class counts match the audit: price x100 614, India price and revenue x10 385 (all now in India, including the row whose region was recovered), EUR price 498 (all Europe after recovery), price 0 with units 295, rebuildable missing units 2,545, not rebuildable 999, units x100 75, revenue x10 425. Units x10 has 293 rows instead of the audit's 294 because one row with ratio 0.1 does not end in 0, so its revenue is treated as the wrong field instead. Revenue mismatch has 184 rows, more than the audit's 89 `other` bucket, because this check uses a tight 1% tolerance: 94 rows the audit put in the about-1 bucket are 1% to 12% off, for example 510 x 344.53 = 175,710.30 recorded as 157,710.30, a digit swap in revenue. problem.md gives lower counts (63 x100, 247 x10, 375 revenue x10, 495 Europe) because it was measured before the price fixes and without the missing-region rows. 41 of the 44 comma values are inflated (25 x100, 16 x10).",

    "fix_prices": "614 prices divided by 100 (#16). 385 India rows had price and revenue divided by 10 (770 register rows, #17). 498 Europe 2022-Q1 rows got the USD list price and recomputed revenue (996 register rows, #19). 295 zero-price rows got the list price and recomputed revenue (590 register rows, #20).",

    "fix_units": "2,545 missing units were rebuilt as revenue / price (#12). 999 rows stay missing: 383 are Latin America ERP migration rows (EV-033; 392 had null units, 9 could be rebuilt) and 616 others have price 0 and revenue 0, which looks like a zero order (619 rows carry `Likely_Zero_Order`, 3 of them inside the ERP window). The 380 missing revenues are all ERP migration rows without units, so they stay missing (#21). 75 units were divided by 100 (#14) and 293 by 10 (#15).",

    "fix_revenue": "609 revenues were recomputed as units x price (#18): 425 that were x10 and 184 that matched no simple factor. 491 negative-unit rows were made positive and flagged `Was_Negative` (982 register rows: units and revenue, #22).",

    "flag_events": "14,153 rows are flagged `Is_Surcharge` (#24). The audit measured 13,879, because it could not measure the 16 SKUs launched in 2022-H2 (no H1 baseline) and it ran before the price x100 and price 0 fixes. One `Is_One_Off_Order` row was flagged (#25), and 383 ERP-migration rows were logged as a real event. The top-5 table confirms THM-044 Latin America 2021-03 (1,498 units, 28 times its series median, revenue consistent) stands out; the next highest row is 19.3 times its median.",

    "values_assert": "Passed on 208,176 rows with units above 0 and known revenue: the largest revenue error is 0.97%, and every price equals its list price (ratio 1.000). All known units are whole and not negative, and every zero-unit row has price 0.",

    "lifecycle": "16 BSS-018 rows (2025-02 to 2025-05) are flagged `Is_Before_Launch`, one more than the audit's 15 because one of them had missing units that were rebuilt in section 7. The cleaned master now has BSS-018 launch 2025-02. No row falls after an EOL date.",

    "lifecycle_assert": "Passed: no sale before the corrected launch month and no row after EOL.",

    "stockouts_clean": "`Fill_Rate_Pct` was recomputed on 4,645 rows where it was more than 0.15 points off, the audit count (#27). The file has 5,830 rows from 2019-01 to 2026-10 with no duplicate keys, and the Lost_Units identity holds on every row.",

    "demand_fn": "No output. The demand function is defined.",

    "demand_apply": "5,804 stockout rows match a sales row and got `Units_Demand = Requested_Units` (#26). The audit's 131 stockout rows without usable train units resolve as follows (#28): 15 of the 41 rows with no train row now match a recovered-region row, 70 of the 90 rows with missing train units already had units rebuilt from revenue, 20 got units from `Shipped_Units`, and 26 new rows were created (`Source = stockout_only`). Of 1,321 back-ordered rows, 251 have their next month in the file and 1,070 do not. For those 1,070, 1,048 next months had a sales row and their demand was reduced by 13,282 units in total, 17 of them floored at 0 (problem.md: 19). 2 next months have unknown units, and 20 have no sales row (problem.md: 33; region recovery and the new rows filled 13). 16 of those 20 fall after 2026-10. 1,925 Electrical Assemblies rows in the chip shortage are flagged `Possible_Constraint`. Totals: Units_Sold 11,704,894, Units_Demand 11,787,225 (+82,331).",

    "demand_assert": "Passed. On the 5,785 stockout rows where requested is at least shipped, train units never exceed requested units (0 rows), so train and the stockout file agree. On the other 45 stockout rows, requested is below shipped because back-orders carried in from the month before were shipped too; there demand (requested) is below units sold on all 45, which is the intended result because carried-in units belong to the earlier month's demand. Every stockout key now has a sales row, and outside stockout and back-order months demand equals units sold.",

    "aggregate": "244,591 rows (244,565 train rows after the region step plus 26 stockout-only) became 244,591 keys. No key is built from more than one row, because the region collision was dropped in section 6. Total units are unchanged.",

    "grid": "The grid has 245,537 rows in 3,083 series. Units_Status: observed 208,201, zero_order 35,411, unknown_units 979, missing_row 946. Of the 946 added months, 930 are holes inside a series span and 16 come after a series' last observed month (up to 2026-10 or EOL). problem.md expected 956 holes after region recovery; the 26 stockout-only rows filled 26 of them. 803 series have at least one added month. The crosstab shows where the two status columns disagree: 44 cells are `zero_order` for sold but `observed` for demand (stockout months where nothing shipped but customers asked for units), and 199 are `observed` for sold but `zero_order` for demand: 158 months whose units were all back-orders from the month before, and 41 stockout months where customers requested 0 and only carried-in back-orders shipped. The 979 `unknown_units` cells are 382 ERP migration cells (3 of them also look like zero orders) and 597 other `Likely_Zero_Order` cells; none is unexplained. The 442 series that hold `Likely_Zero_Order` cells have 41.6% zero months among their known months, against 14.5% for all series, which supports reading these cells as probable zero orders.",

    "grid_assert": "All checks passed. The only test series without history are the 10 cold-start series of PMP-020, PTC-029 and THM-012.",

    "macro": "The two 2022-06 rows differ only in PMI (53.9 vs 52.7) and the new-vehicle orders index (102.9 vs 104.3); both were averaged to 53.3 and 103.6 (#31, 2 register rows). PMI 2023-05 became 47.9 (#32), the 12 values of 2019 auto production were multiplied by 100 (#33), and 5 missing cells were interpolated (#34).",

    "macro_assert": "Passed: 113 months from 2019-01 to 2028-05, no gaps, no missing values, PMI from 41.1 to 63.6. The mean absolute auto production change is now 2.92 in 2019, on the same percent scale as later years (0.94 to 17.71).",

    "events": "20 day-precision start dates and 1 open-ended event (EV-052, now ending 2028-05-31) were logged (#35). The 3 customer events split cleanly: Nexon Motor Group / Europe, Helios Auto Parts / India, Orion Driveline / North America. The 68 events expand to 150 event-month rows. Day-precision events get partial shares, for example Lunar New Year 2019 is active 10 of 28 days of February (0.3571).",

    "events_assert": "Passed: all 68 events have month rows, every share is above 0 and at most 1, and every month-precision event covers its months fully (0 months below 1).",

    "export": "6 parquet files were written and read back: clean_monthly 245,537 x 34, sku_master_clean 601 x 10, stockouts_clean 5,830 x 11, macro_clean 113 x 11, events_clean 68 x 11, events_monthly 150 x 9. anomaly_register.csv has 70,954 rows covering all 35 issues, and cleaning_summary.csv has one row per issue. Register rows can exceed the audit count when one record changes in two columns (for example India x10: 385 rows, 770 register rows) or when a flag covers more rows than the error count (surcharge).",

    "before_after": "The raw line sits above the clean lines in every year (for example 2025: raw 1,800,678, clean 1,675,198), mainly because the units x10 and x100 errors inflate it. In 2025 alone those errors added 154,710 units. Demand exceeds units sold most in 2021 (+36,986) and 2022 (+25,561), the chip-shortage years. In other years the gap is 2,461 to 4,275 units.",

    "latam_erp": "With missing units read as 0, Latin America shows 15,862 units in 2023-03 against 17,682 in 2023-02 and 20,626 in 2023-06, a false dip. About 126 to 129 rows a month have unknown units in 2023-03 to 2023-05. Scaled to all rows, the months are 21,605, 22,506 and 24,601, in line with the surrounding months, so the dip comes from missing data, not lower demand.",

    "register_overview": "Register rows by category: data error 45,080, real event 23,314, unknown 2,542, master data error 18. The largest issues in the chart are the surcharge flag (#24, 14,153 rows), date formats (#2, 9,967), stockout demand (#26, 8,777) and the label fixes (#5, #6, #8, #9). In the final grid, 84.79% of cells are observed, 14.42% are zero orders, 0.40% have unknown units and 0.39% are missing rows.",

    "summary": """## 15. Summary of cleaning

All counts come from this run on de-duplicated rows unless "raw" is stated. Issue numbers follow `problem.md` section 6 and the `Issue_ID` column of the register.

| # | Issue | Rows affected | Action taken |
|---|---|---|---|
| 1 | Duplicate Record_ID | 3,682 dropped (2,946 copies, 732 with different units, 4 load time only) | Kept latest `Load_Timestamp` |
| 2 to 4 | Dates | 9,967 formats, 30 year 2062, 246 Month values | Parsed to month start, 2062 read as 2026, Year/Month rebuilt from Date |
| 5, 6, 8, 9 | Label variants | SKU 3,683, region 6,117, channel 3,683, customer 2,455 | Explicit maps; customers by normalising and fuzzy match |
| 7 | Missing region | 737 | 722 gap matches, 15 SKU + customer fallbacks; the 1 fallback that landed on an existing key was dropped and logged |
| 10, 11 | Family / description missing | 1,228 / 982 | Filled from sku_master |
| 12, 21 | Missing units / revenue | 3,544 / 380 | 2,545 rebuilt, 20 from stockouts, 979 left missing (382 ERP migration and 600 likely zero orders with price 0 and revenue 0, 3 in both; all flagged) |
| 13 to 15 | Units format and scale | 44 commas, 75 x100, 293 x10 | Parsed and divided |
| 16, 17, 19, 20 | Price errors | 614 x100, 385 India x10, 498 EUR, 295 zero | Divided or replaced by the list price, revenue recomputed |
| 18 | Revenue does not reconcile | 609 | Recomputed as units x price |
| 22 | Negative units | 491 | abs(), flagged `Was_Negative` |
| 23 | Missing months | 946 grid cells | Added with missing units, `Units_Status = missing_row` |
| 24, 25 | Real price surcharge, one-off order | 14,153 / 1 | Kept, flagged |
| 26 | Stockouts | 5,804 demand = requested, 1,048 back-order months reduced, 1,925 possible constraints | `Units_Demand` built, flags added |
| 27, 28 | Fill rate, stockout rows without units | 4,645 / 46 (20 filled, 26 created) | Recomputed / filled from the stockout file |
| 29, 30 | Master data | PMP-004 business unit; BSS-018 launch | Fixed in `sku_master_clean`; 16 early sales flagged |
| 31 to 34 | Macro | 2 duplicate rows, 1 PMI, 12 YoY values, 5 cells | Averaged, rescaled, interpolated |
| 35 | Events | 20 day-precision dates, 1 open-ended | Expanded to month shares, EV-052 ends 2028-05-31 |

**What 03_eda and later notebooks should know:**

- Use `Units_Demand` as the training target (business rule 7) and `Units_Sold` for "what was shipped" views. They differ only on stockout months and on months after a back-order.
- `Units_Status` describes `Units_Sold`; `Demand_Status` describes `Units_Demand`. Build zero-order masks, intermittency classes and "months since last order" features from `Demand_Status`. The two disagree on 243 cells: 44 stockout months with nothing shipped but positive demand, and 199 months with units shipped but demand 0 (158 where the previous month's back-order covered all units, 41 stockout months where only carried-in back-orders shipped).
- Missing is not zero. `Units_Status` is `unknown_units` (979 cells) or `missing_row` (946 cells) where units are missing; mask these or impute them on purpose. Of the 979 unknown cells, 382 are `Is_ERP_Migration` (the reason for a false Latin America dip in 2023-03 to 2023-05) and 600 carry `Likely_Zero_Order` (3 cells have both). The `Likely_Zero_Order` cells have price 0 and revenue 0, the exact pattern of every zero-order row, and their series have 41.6% zero months against 14.5% overall. They are left missing here because business rule 3 says a missing value is not a zero, but they are most of the unknown cells: 03_eda should decide whether to set them to 0 (keeping the flag) rather than masking them, since masking them would bias the zero rate of those 442 series downwards.
- `Possible_Constraint` (1,925 Electrical Assemblies cells in the 2021-03 to 2022-09 chip shortage, not in the stockout file) still has `Units_Demand = Units_Sold`, so their demand is probably understated. 04 and 05 should either mask them in training or estimate an uplift, and backtest that choice.
- Back-orders from 2026-10 (16 stockout rows) ship in 2026-11, the first forecast month. Their next month is outside the history, so they could not be subtracted; expect 2026-11 shipments to include them.
- Flags for modelling choices: `Was_Negative` (test abs() vs drop), `Is_One_Off_Order` (cap or exclude), `Is_COVID` (2020-03 to 2020-08, real but unrepeatable), `Possible_Constraint` (see above), `Is_Surcharge` (price feature), `Region_Recovered`, `Units_Rebuilt`, `Is_Stockout`, `Backorder_Adjusted`.
- The 10 cold-start test series (PMP-020, PTC-029, THM-012) have no history; use `Replaces_SKU` in `sku_master_clean`.
- Event flags come from `events_monthly.parquet`: join on month and on scope (Global, Region, Product_Family, Channel, or Customer + Region). `Share_Of_Month_Active` is below 1 for day-precision events.
""",
}
