RESULTS = {
    "imports": "No output. Libraries and folder paths are ready.",

    "load": "All 7 files loaded: train 248,248 rows x 15 columns, test 58,219 x 10, sample_submission 5 x 4, sku_master 601 x 10, macro 114 x 11, stockouts 5,830 x 11, events 68 x 7.",

    "aliases": "No output. The short names `train`, `test`, `sku`, `macro`, `stockouts`, `events` and `sample_submission` now point to the loaded tables.",

    "overview": "train has 2,946 fully duplicated rows and 6,738 missing cells, so it needs the most attention. sku_master has 1,184 missing cells, but these are the optional `EOL_Date` and `Replaces_SKU` fields. macro has 5 missing cells and events has 1. test, sample_submission and stockouts have no missing cells and no duplicated rows.",

    "profile": "In train, `Record_ID` has 244,566 distinct values for 248,248 rows, so IDs repeat. `SKU_ID` has 2,659 distinct values, `Customer_Name` 220, `Sales_Channel` 17 and `Region` 30, far more than the real number of products, customers, channels and regions. `Date` has 667 distinct strings for only 94 months. Values with extra spaces: `Region` 1,315, `SKU_ID` 749, `Sales_Channel` 161. test has clean counts (595 SKUs, 12 customers, 4 channels, 6 regions) and no extra spaces anywhere.",

    "missing": "train: `Units_Sold` 3,362 missing (1.35%), `Product_Family` 1,252, `SKU_Description` 996, `Region` 745, `Revenue_USD` 383. sku_master: `EOL_Date` and `Replaces_SKU` 592 each (expected, most SKUs are still active). macro: 1 missing cell in each of 5 indicator columns. events: 1 missing `End_Date`.",

    "missing_heatmap": "Heatmaps are drawn for train, sku, macro and events. test, sample_submission and stockouts have no missing values, so they are skipped. In train the gaps are thin scattered lines, not large blocks.",

    "date_columns": "Date columns found: train `Date` and `Load_Timestamp`; test, sample_submission, macro and stockouts `Date`; sku `Launch_Date` and `EOL_Date`; events `Start_Date` and `End_Date`.",

    "date_formats": "train `Date` uses 7 shapes: `YYYY-MM` 238,281; `YYYY/MM` 1,703; `Mon YYYY` 1,689; `YYYY-MM-DD` 1,672; `Mon-YYYY` 1,659; `MM/YYYY` 1,623; `MM-YYYY` 1,621. So 9,967 values are not `YYYY-MM` (`Mon YYYY` plus `Mon-YYYY` is 3,348). `Load_Timestamp` is always `YYYY-MM-DD HH:MM:SS`. test, sample_submission, sku, macro and stockouts use only `YYYY-MM`. events mixes formats: `Start_Date` has 48 `YYYY-MM` and 20 `YYYY-MM-DD`; `End_Date` has 47 `YYYY-MM`, 20 `YYYY-MM-DD` and 1 missing.",

    "date_parse": "All 248,248 train dates could be read (0 failures). Years run 2019 to 2026, plus 30 rows with year 2062, which is impossible for a sales history.",

    "date_vs_load": "248,218 rows were loaded exactly 1 month after their `Date`. The other 30 rows show a lag of -431 months: their `Date` year is 2062 while they were loaded in 2026. Their `Year` column says 2026, so 2062 is a typo for 2026 (digits swapped).",

    "date_vs_year_month": "The `Year` column differs from the Date year on 30 rows, all of them the 2062 rows. The `Month` column differs from the Date month on 246 rows, and in every case it is exactly one month ahead. Because the load lag is 1 month for all rows, the `Date` column is the one to trust. The cell also builds a month key (2062 read as 2026) that later cells use for grouping.",

    "labels_summary": "`Region`: 30 distinct raw values against 6 clean ones; 6,199 rows (24 distinct spellings) are not clean, plus 745 missing. `Sales_Channel`: 17 raw vs 4 clean; 3,745 rows (13 spellings). `Customer_Name`: 220 raw vs 12 clean; 2,490 rows (208 spellings). `SKU_ID`: 2,659 raw values against 601 SKUs in sku_master; 3,741 rows (2,061 spellings) are not exact master IDs.",

    "labels_values": "Region variants are case changes (`INDIA`, `india`), abbreviations (`APAC`, `EU`, `LATAM`, `NA`, `N. America`, `MEA`, `ME&A`) and spelling changes (`Asia-Pacific`, `Latin-America`, `Middle East and Africa`). Note that some correct-looking values such as `India` also appear as variants because they carry extra spaces. Channel variants include `Tier 1 Distributor`, `T1 Distributor`, `OEM Direct`, `Direct-OEM`, `After-market` and case changes. Customer variants are upper case, double spaces (`Quantum  Drive Systems`) and an ` Inc.` suffix; the full list also has typos.",

    "region_map": "The lookup covers every non-missing region (0 left over). Raw rows per mapped region: India 44,153; Europe 44,017; Asia Pacific 44,006; Latin America 43,811; North America 42,501; Middle East & Africa 29,015; missing 745. Middle East & Africa is smaller because that market opened in 2022.",

    "sku_variants": "The 2,659 raw SKU values reduce to 598 canonical SKUs, all of which exist in sku_master. 3,741 rows have a non-canonical SKU_ID. Problem types: lower case 768, missing hyphen 767 (for example `THM008`), leading or trailing space 749, dropped leading zeros 738 (for example `BSS-38`), underscore instead of hyphen 719 (for example `HYD_006`). The example table shows raw values next to their canonical form.",

    "id_repeats": "train `Record_ID` repeats on 3,682 rows (244,566 distinct IDs), which should not happen. sku_master `SKU_ID` and events `Event_ID` are unique, as they should be. Repeated SKU_ID in train, test, sample_submission and stockouts is normal because each SKU has one row per month and region.",

    "record_dups": "All 3,682 repeated Record_IDs appear exactly twice (7,364 rows). 2,946 of the extra rows are exact copies. The other 736 pairs differ: 732 differ in `Units_Sold`, `Revenue_USD` and `Load_Timestamp` together, and 4 differ only in `Load_Timestamp`. No other column ever differs. The examples show the same sale loaded twice a few weeks apart with different units, so the later load is likely a correction. (problem.md says 732 pairs differ; that is the count with different units. 4 more pairs differ only in load time.)",

    "dedup_mask": "Keeping the latest load per Record_ID leaves 244,566 of 248,248 rows. The `duplicate_report` table combines the ID repeat counts with the Record_ID summary: 3,682 extra rows, 2,946 exact copies, 736 pairs that differ.",

    "numeric_failures": "Only `Units_Sold` has unreadable values: 262 in total, 218 are a dash `-` and 44 use a thousands separator (for example `9,600`). `Unit_Price_USD` and `Revenue_USD` read cleanly.",

    "numeric_convert": "`Units_Sold`: 3,580 missing after conversion (3,362 empty plus 218 dashes; 3,544 dedup), 497 negative (491 dedup) and 35,805 zero (35,390 dedup). `Unit_Price_USD`: none missing or negative, 36,777 zero. `Revenue_USD`: 383 missing (380 dedup), 497 negative, 36,729 zero. All 497 negative-unit rows also have negative revenue. The 44 comma values range from 1,060 to 16,300 units (median 2,470), much larger than a normal month, so most are probably inflated as well as badly formatted.",

    "revenue_ratio": "Rows that cannot get a positive ratio: units missing 3,580 (3,544 dedup), revenue missing 383 (380), units 0 35,805 (35,390), price 0 with units above 0 299 (295 dedup). In total 39,684 rows (39,229 dedup) have no ratio, which is exactly units 0 + units missing + price 0, because every revenue-missing row also has missing units. On all 299 price-0 rows the revenue is also 0. The 497 negative-unit rows (491 dedup) are not excluded: all of them also have negative revenue, so their ratio is positive and they stay in the check. The crosstab shows all 380 dedup revenue-missing rows lack units too, so revenue cannot be recomputed from units x price for any of them. Of the 3,544 dedup missing-unit rows, 2,545 have revenue and a price above 0, so units = revenue / price can be rebuilt; 380 lack revenue and 619 have price 0 (with revenue 0), so those 999 cannot be rebuilt. 208,564 rows have a usable positive ratio.",

    "revenue_hist": "Most rows sit at 0 (revenue is correct). Smaller spikes appear at -2, -1 and +1, which are scale errors of 100 times too low, 10 times too low and 10 times too high. The count axis is on a log scale so the small spikes are visible.",

    "revenue_buckets": "Ratio buckets (raw / dedup rows): about 1: 207,044 / 203,840; about 0.01: 696 / 689; about 10: 437 / 425; about 0.1: 296 / 294; other: 91 / 89; not computable: 39,684 / 39,229. A ratio of 0.01 comes from units or price 100 times too high, 0.1 from units 10 times too high, and 10 from revenue 10 times too high. The 497 negative-unit rows all sit in the about-1 bucket. `revenue_audit` keeps only the 41,701 flagged rows: units 0 35,805, units missing 3,580, about 0.01 696, negative units with ratio about 1 497, about 10 437, price 0 299, about 0.1 296, other 91 (zero-unit rows are kept so the cleaning notebook can see them).",

    "price_median": "On 208,214 dedup rows with price above 0, 192,838 are within 3% of their SKU-year reference price. Clear groups stand out: about x10 has 385 rows, 384 in India and 1 with missing region; about x100 has 614 rows spread over all regions; 0.8 to 0.9 (10 to 20% low) has 498 rows, 495 in Europe and 3 with missing region; +6% has 13,879 rows spread evenly over regions. The 0.9 to 0.97 bucket is empty. (With a plain full-year median, 4,390 rows from 2022-01 to 2022-06 fell into 0.9 to 0.97 at exactly 1/1.06 = 0.943 and the +6% bucket held only 5,046 rows, because for many SKUs the surcharged price was the 2022 median. Leaving July to December out of the 2022 reference removes that artefact.)",

    "price_findings": "All 385 price x10 rows also have revenue x10 (revenue / (units x price) is still about 1), and 384 of them are India, so in India both price and revenue are 10 times too high (problem.md counts 385; the extra row has a missing region and likely belongs to India too). The 614 price x100 rows appear in every region (prices in cents). The 498 low-price rows are Europe (495) plus 3 missing-region rows, all in 2022-01 (169), 2022-02 (165) and 2022-03 (164), which suggests euro prices stored as US dollars. The ratio-about-0.01 bucket from the revenue check has 689 dedup rows: 614 are these price x100 rows and the other 75 are units x100 cases, so the two checks overlap. The 13,879 +6% rows all fall in 2022-07 to 2022-12 (2,220 to 2,393 a month), matching the real raw-material surcharge (EV-027). No rows fall in 0.9 to 0.97. `price_consistency_audit` keeps the 1,497 error rows (614 x100, 498 low, 385 x10) and leaves out the 13,879 surcharge rows because they are not errors.",

    "sku_sets": "train has 598 canonical SKUs and sku_master has 601 unique SKUs. No SKU is only in train. 3 SKUs are only in the master: `PMP-020`, `PTC-029` and `THM-012`. All 3 are Planned Launch products (2027-06, 2027-03 and 2027-10) that replace `PMP-003`, `PTC-005` and `THM-001`.",

    "sku_lifecycle": "15 sales rows come before the launch date, all for `BSS-018`: sales from 2025-02 to 2025-05 while the master says launch 2025-06. No SKU has sales after its `EOL_Date` (0 rows).",

    "sku_bu": "`Product_Family` in train always agrees with the master (0 mismatches). `Business_Unit` disagrees on 524 dedup rows, all for `PMP-004`: train says Advanced Manufacturing, the master says Power & Drive Systems. Inside the master, Precision Machined Parts maps to Advanced Manufacturing for 86 SKUs and to Power & Drive Systems for 1 SKU (PMP-004), so the master entry is the odd one out.",

    "test_checks": "test has 58,219 rows from 2026-11 to 2028-05 (19 months), no missing cells, no extra spaces and no duplicate (Date, SKU_ID, Region) keys. All SKUs are in sku_master and all regions are among the 6 clean ones. It has 595 SKUs, 6 regions, 4 channels, 12 customers and 3,068 series.",

    "test_history": "10 test series have no train history (cold start): `PMP-020` in 4 regions, `PTC-029` in 3 and `THM-012` in 3, the three planned launches. 156 test rows fall after the SKU's EOL date: `PTC-005` 72, `PMP-003` 54, `THM-001` 30. These are the SKUs being replaced, so their forecast should be 0.",

    "stockouts": "5,830 rows with no duplicate keys. The Lost_Units formula holds on all 5,830 rows. `Fill_Rate_Pct` can be recomputed on 5,005 rows, but only 360 match within 0.15 points; 4,645 do not, and the file value is a median 1.28 points higher, so the column should be recomputed from the units. Against dedup train rows with a known region, 41 stockout rows have no matching train row and 90 more match a train row whose `Units_Sold` is missing, so 131 rows have no usable train units (the number in problem.md). For 15 of the 41, a train row with a missing region exists for the same SKU and month, so they are likely the same sale and will match once regions are recovered; only 26 have no candidate train row. Where units exist, `Shipped_Units` equals train units on 5,637 rows and differs on 62. Reasons: Semiconductor allocation 4,314, Logistics delay 391, Supplier quality hold 381, Capacity constraint 377, Tooling breakdown 367.",

    "macro": "2022-06 appears twice (2 rows, not identical). They differ in `ISM_Manufacturing_PMI` (53.9 vs 52.7) and `New_Vehicle_Orders_Index` (102.9 vs 104.3). The file has 113 distinct months from 2019-01 to 2028-05 with no gaps. 5 indicator cells are missing: 2019-07 `Vehicle_Inventory_Days`, 2020-09 `Fuel_Price_Index`, 2021-02 `Industrial_Util_Rate_Pct`, 2023-08 `New_Vehicle_Orders_Index`, 2024-11 `EV_Adoption_Index`.",

    "macro_ranges": "`ISM_Manufacturing_PMI` has a minimum of 4.79 (2023-05) while its middle half runs 49.4 to 53.6, a decimal shift (should be about 47.9). `Auto_Production_YoY_Pct` has a mean absolute value of 0.029 in 2019 against 0.9 to 17.7 in later years, so the 12 values for 2019 are stored as fractions instead of percent. Other indicators look plausible, including real 2020-04 shocks (orders index 60.1, utilisation 64.9%).",

    "events": "events has 48 `YYYY-MM` and 20 `YYYY-MM-DD` start dates. One event is open-ended: `EV-052` (Helios Auto Parts second Indian line, from 2025-09) has no End_Date. Scope types: Region 48, Global 15, Customer 3, Product_Family 1, Channel 1. No event starts after it ends.",

    "issue_register": "The register lists 42 issues with the counts from this run. The main ones are listed in the summary at the end of the notebook.",

    "export": "16 CSV files were written to `reports/audit/`. `revenue_consistency_audit.csv` now holds only the 41,701 flagged rows instead of all 248,248, and `price_consistency_audit.csv` holds 1,497 rows (the real 2022 surcharge rows are left out). No cleaned data was written.",

    "summary": """## 16. Summary of findings

All counts come from this run. "Dedup" means after keeping the latest load per Record_ID. The last column is the suggested next step for the cleaning notebook.

| # | File | Issue | Count | Next step |
|---|---|---|---|---|
| 1 | train | Repeated `Record_ID` | 3,682 extra rows; 2,946 exact copies; 736 pairs differ (732 in units and revenue, 4 only in load time) | Keep the row with the latest `Load_Timestamp` |
| 2 | train | `Date` not in `YYYY-MM` | 9,967 rows in 6 other formats | Parse every format to a month |
| 3 | train | Date year 2062 | 30 rows | Read as 2026 (Year column and load date agree) |
| 4 | train | `Month` column one month ahead of `Date` | 246 rows | Rebuild Year and Month from Date |
| 5 | train | `SKU_ID` variants | 3,741 rows; 2,659 values become 598 SKUs | Canonicalise to `AAA-NNN` |
| 6 | train | `Region` variants / missing | 6,199 rows / 745 missing | Map to 6 regions; recover missing regions from series gaps |
| 7 | train | `Sales_Channel` variants | 3,745 rows (17 values, 4 clean) | Map to 4 channels |
| 8 | train | `Customer_Name` variants | 2,490 rows (220 values, 12 clean) | Fuzzy-map to 12 customers |
| 9 | train | `Product_Family` / `SKU_Description` missing | 1,252 / 996 rows | Fill from sku_master |
| 10 | train | `Units_Sold` missing or `-` | 3,362 + 218 rows (3,544 dedup) | Treat as unknown, not zero. Rebuild units = revenue / price for the 2,545 dedup rows that have both; impute or mask the other 999 (380 without revenue, 619 with price 0) |
| 11 | train | `Units_Sold` with thousands separator | 44 rows | Remove the comma, then check the scale |
| 12 | train | Negative `Units_Sold` | 497 rows (491 dedup) | Flag; decide sign handling in the backtest |
| 13 | train | Revenue missing | 383 rows (380 dedup), all with `Units_Sold` missing too | Cannot be recomputed from units x price; impute or mask with the row's units (see row 10) |
| 14 | train | Price 0 with units above 0 | 299 rows (295 dedup) | Fill price from the SKU-year median |
| 15 | train | Revenue ratio about 0.01 / 0.1 / 10 | 689 / 294 / 425 dedup rows; the 689 include the 614 price x100 rows of row 16, leaving 75 units x100 rows | Fix units, price or revenue scale (count the 614 only once) |
| 16 | train | Price x100 vs SKU-year median | 614 dedup rows, all regions (also inside row 15's about 0.01 bucket) | Divide price by 100 |
| 17 | train | Price and revenue both x10, India | 385 dedup rows (384 India, 1 missing region) | Divide price and revenue by 10 |
| 18 | train | Europe prices 10 to 20% low, 2022-01 to 2022-03 | 495 Europe rows (498 with 3 missing-region rows) | Replace with the SKU-year price |
| 19 | train | Price +6% in 2022-07 to 2022-12 | 13,879 dedup rows (reference price leaves out 2022-07 to 2022-12) | Real surcharge (EV-027); keep |
| 20 | sku_master | `PMP-004` business unit | 1 SKU, 524 dedup train rows | Use Advanced Manufacturing |
| 21 | sku_master | `BSS-018` sold before launch | 15 rows (2025-02 to 2025-05) | Keep sales; treat launch as 2025-02 |
| 22 | test | Series with no history | 10 (PMP-020, PTC-029, THM-012) | Use the replaced SKU's history |
| 23 | test | Rows after EOL | 156 (PTC-005, PMP-003, THM-001) | Forecast 0 |
| 24 | stockouts | `Fill_Rate_Pct` wrong | 4,645 of 5,005 computable rows | Recompute from units |
| 25 | stockouts | No usable train units | 131 rows (41 with no known-region train row, 90 units missing); 15 of the 41 have a missing-region train row for the same SKU and month | Recover regions first, then rematch; use `Requested_Units` for what is left |
| 26 | macro | Duplicate month 2022-06 | 2 rows (PMI and orders index differ) | Keep one or average |
| 27 | macro | PMI 4.79 in 2023-05 | 1 cell | Set to 47.9 or interpolate |
| 28 | macro | `Auto_Production_YoY_Pct` as fraction in 2019 | 12 rows | Multiply by 100 |
| 29 | macro | Missing indicator cells | 5 cells | Interpolate |
| 30 | events | Day-precision dates; open-ended event | 20 start dates; 1 event (EV-052) | Expand to months; treat EV-052 as ongoing |

Checks that passed: test has clean labels and unique keys; sku_master SKUs are unique; the stockout `Lost_Units` formula holds on every row; no SKU sells after its EOL date; macro covers every month from 2019-01 to 2028-05; no event ends before it starts.
""",
}
