# Celeris Automobili Industrial: Problem Analysis

This document explains the challenge in `Problem_Statement_Extended.pdf`, describes every file in `student_data/`, lists the data-quality issues found by profiling the data, and proposes an approach for the one-week project.

All counts come from two profiling scripts run against the raw CSVs:

- `.agents/tasks/task-problem-analysis/inspect_data.py` (raw profile, output in `inspect_output.txt`)
- `.agents/tasks/task-problem-analysis/inspect_clean.py` (second pass after label canonicalisation and de-duplication, output in `inspect_clean_output.txt`)

Run both from the workspace root. "Dedup" below means: one row per `Record_ID`, keeping the latest `Load_Timestamp`.

---

## 1. Problem summary

**Business context.** Celeris is a fictional tier-1 supplier of automotive and industrial components. It sells about 600 SKUs in 7 product families to OEMs and distributors across 6 regions. Monthly forecasts per SKU and region drive procurement, production scheduling and inventory.

**History.** Sales run from January 2019 to October 2026. The data is a raw ERP extract and covers a pandemic (2020), a chip shortage (2021 to 2022), an inflation spike (2022 to 2023), the shift to electric vehicles, and the opening of a new region (Middle East & Africa, January 2022).

**What you must deliver.**

1. A cleaned dataset with one row per Date-SKU-Region.
2. An anomaly register that separates data errors (fix them) from real events (model or exclude them, and explain).
3. A forecast of `Units_Sold` for every row of `test.csv`, November 2026 to May 2028 (19 months).
4. A local dashboard app with a training-data part and a prediction part that share filters.

The project runs for one week, solo or in teams of 2 to 3. Each workstream has Core, Advanced and Expert tiers. Everyone must finish Core; the higher tiers separate the strongest submissions.

---

## 2. Target, horizon, submission and evaluation

| Item | Value |
|---|---|
| Target | `Units_Sold`: units customers request for delivery in the month. In the forecast window this means **unconstrained demand** (business rule 7). |
| Grain | Month x SKU_ID x Region (each test series also carries one Customer_Name and one Sales_Channel) |
| Forecast window | 2026-11 to 2028-05, 19 months |
| Rows to predict | 58,219 (3,068 SKU-Region series) |
| Submission columns | `Date, SKU_ID, Region, Units_Sold_Forecast` |
| Submission rules | Non-negative integer, no blanks, one row for every row of `test.csv`. Join key is `(Date, SKU_ID, Region)`, which is unique in test. |

**Evaluation.** The PDF does not state a leaderboard metric for the test submission. The only metrics it names are for your own backtest, shown in the "Forecast & accuracy" dashboard view: **WAPE and bias by family, region and horizon**. The Advanced tier asks for a rolling-origin backtest with a 19-month horizon. The safe assumption is that the hidden score is WAPE-like (sum of absolute errors divided by sum of actuals), so the forecast should get high-volume series right and avoid systematic bias. Part of the grade is also qualitative: telling errors apart from real events, and the quality of the dashboard.

Definitions to use in the backtest:

- WAPE = sum(|actual - forecast|) / sum(actual)
- Bias = (sum(forecast) - sum(actual)) / sum(actual)

---

## 3. Business rules and what they mean for modelling

| # | Rule (from the PDF) | Implication |
|---|---|---|
| 1 | `Date` is authoritative; trust it over `Year`/`Month`. | Parse `Date` from all its formats and rebuild `Year`/`Month` from it. One exception found: 30 rows have Date year 2062, which is a transposed 2026 (their `Year` column says 2026 and they were loaded in 2026). |
| 2 | A repeated `Record_ID` means a double load; keep the row with the latest `Load_Timestamp`. | 3,682 extra rows to drop. In 732 of the pairs the units differ, so the choice of row matters. |
| 3 | `Units_Sold = 0` means no order. A missing row is not a zero. | Do not fill gaps with 0 blindly. Many in-series gaps (722 of 1,678) are rows whose region was dropped, and they can be restored (issue 7). The rest are skipped order cycles or lost data and should be imputed or masked. Null `Units_Sold` is also not zero: the Latin America ERP migration (March to May 2023) left 392 rows with null units, not missing rows (issue 12). |
| 4 | Prices are per SKU, in USD, equal in every region, and change on 1 January, except surcharges listed in the events calendar. | Use the SKU-year median price as a reference to detect unit and currency errors in price and revenue. The 6% surcharge in July to December 2022 (EV-027) is real. |
| 5 | No sales after an SKU's `EOL_Date` or before a planned launch's `Launch_Date`. | Force the forecast to 0 after EOL (156 test rows). Treat sales before launch as master-data errors or early launches. |
| 6 | Customers order on their own cycle (monthly, bi-monthly, quarterly), and the cycle can change. | Many series are intermittent by design. Zeros are structured, so features such as "months since last order" and detected cycle length matter. |
| 7 | The forecast window has no supply limits. Forecast unconstrained demand. | Train on demand, not on constrained shipments. Replace shipped units with `Requested_Units` in stockout months and remove the back-order spillover from the following month, using the train row when that month is not in the stockout file (true for 1,070 of 1,321 back-ordered rows). The stockout file is incomplete, so infer other constrained months. |

The PDF also warns to expect duplicates, missing values and rows, inconsistent labels and dates, quantities or prices that do not reconcile, unit and currency mistakes, reference data that contradicts transactions, and real but unusual demand (one-off orders, disruptions, stockouts, account changes).

---

## 4. Datasets

### 4.1 Overview

| File | Rows | Columns | Period | Clean? |
|---|---|---|---|---|
| `train.csv` | 248,248 | 15 | 2019-01 to 2026-10 (94 months after date fixes) | No |
| `test.csv` | 58,219 | 10 | 2026-11 to 2028-05 (19 months) | Yes |
| `sample_submission.csv` | 5 | 4 | 2026-11 to 2027-03 (one series only) | Format example |
| `sku_master.csv` | 601 | 10 | Launch dates 2009-01 to 2027-10 | Mostly, one contradiction found |
| `inventory_stockouts.csv` | 5,830 | 11 | 2019-01 to 2026-10 | Incomplete; `Fill_Rate_Pct` unreliable |
| `events_calendar.csv` | 68 | 7 | 2019-01 to 2028-08 | Mixed date formats |
| `macro_indicators.csv` | 114 | 11 | 2019-01 to 2028-05 | No |

### 4.2 train.csv (sales history)

**Columns:** `Record_ID, Date, Year, Month, Product_Family, Business_Unit, SKU_ID, SKU_Description, Customer_Name, Sales_Channel, Region, Units_Sold, Unit_Price_USD, Revenue_USD, Load_Timestamp`.

`Date` is the requested delivery month. Orders are booked 2 to 3 months earlier. Every row was loaded into the warehouse in the month after its `Date` (load lag is exactly 1 month for all 248,248 rows); the latest load is 2026-11-23.

**Shape after cleaning keys.**

| Measure | Raw | After canonicalisation + dedup |
|---|---|---|
| Rows | 248,248 | 244,566 |
| Distinct SKU_ID values | 2,659 | 598 |
| Distinct Region values | 30 (plus 745 nulls) | 6 (737 nulls remain after dedup) |
| Distinct Sales_Channel values | 17 | 4 |
| Distinct Customer_Name values | 220 | 12 |
| Distinct Date strings | 667 | 94 months |
| Date-SKU-Region keys with more than 1 row | 3,685 | 0 (for rows with a known region) |
| SKU-Region series | n/a | 3,083 |

**Key statistics (dedup, canonical labels).**

- Zero-unit rows: 35,390 (14.47% of series-months). Every zero-unit row also has price 0.
- Series start: 1,984 series start in 2019-01 and 466 start in 2022-01, when Middle East & Africa opened (EV-024). In total 1,099 series start after 2019-01.
- Series per region: India 521, Middle East & Africa 520, Europe 517, Asia Pacific 515, Latin America 511, North America 499.
- 1,262 series have at least one missing month inside their active span, 1,678 missing series-months in total. 722 of these gaps are filled by null-region rows of the same SKU, month and customer (issue 7). After that recovery, 956 gaps remain in 809 series.
- 46 series end before 2026-10. These are mostly discontinued SKUs; 25 train series do not appear in test.
- 23 series changed customer at least once during the history.
- Syntetos-Boylan demand classes (computed before region recovery, with missing months counted as zero for this classification only, so the counts will shift slightly after cleaning): smooth 1,936, intermittent 689, erratic 360, lumpy 98. 531 series have zeros in at least 40% of months, 239 in at least 60%.
- Units by channel (dedup, before value-error fixes): Direct OEM 5,137,326; Tier-1 Distributor 3,846,487; Aftermarket 1,859,062; Export 1,152,326.

**Monthly totals show the known shocks** (dedup units, raw values):

- COVID-19: 100,404 units in 2020-03 fell to 51,416 in 2020-04 and 53,074 in 2020-05, recovering by 2020-09 (107,237).
- Post-COVID rebound peak: 156,306 in 2021-05.
- Pre-buying before the 9% price increase announced in November 2022 (EV-030, EV-031): 132,440 in 2022-11 and 141,526 in 2022-12, then 107,127 in 2023-01. In comparison, 2023-12 (119,174) to 2024-01 (128,859) shows no dip before the 4.5% increase in 2024.
- Annual units: 2019 1,332,227; 2020 1,074,279; 2021 1,548,661; 2022 1,469,084; 2023 1,524,736; 2024 1,729,724; 2025 1,722,818; 2026 (10 months) 1,444,990 (raw, dedup, before value-error fixes, with the 2062 rows counted separately).

**EV shift** (units by `Powertrain_Application` from sku_master, dedup, before value-error fixes):

| Year | EV | ICE | Universal |
|---|---|---|---|
| 2019 | 44 | 318,942 | 1,022,125 |
| 2021 | 22,598 | 307,861 | 1,223,176 |
| 2023 | 89,956 | 233,867 | 1,206,052 |
| 2025 | 163,951 | 231,503 | 1,399,154 |
| 2026 (Jan to Oct) | 152,720 | 189,972 | 1,114,165 |

EV demand grows fast while ICE demand shrinks. This matches `EV_Adoption_Index` in the macro file, which rises from a 2019 mean of 42.7 to 91.1 in 2026 and flattens at 92.7 (2027) and 91.5 (2028, Jan to May).

### 4.3 test.csv (rows to forecast)

**Columns:** same as train without `Record_ID, Units_Sold, Unit_Price_USD, Revenue_USD, Load_Timestamp`.

- 58,219 rows, no nulls, no duplicate `(Date, SKU_ID, Region)` keys.
- 595 SKUs, 6 regions, 4 channels, 12 customers, 7 families. All labels are already clean.
- 3,068 series. 3,058 series run the full 19 months. Rows per month grow from 3,058 (2026-11) to 3,068 (2027-10 onward) as launches arrive.
- Series by region: Middle East & Africa 518, India 517, Europe 514, Asia Pacific 511, Latin America 510, North America 498.
- Each test series has a single customer and channel over the horizon, and for all series with history they equal the last customer and channel seen in train.
- **Cold start:** 10 series have no history at all. They belong to 3 planned launches:
  - `PMP-020` (EV, replaces `PMP-003`), 4 series from 2027-06
  - `PTC-029` (EV, replaces `PTC-005`), 3 series from 2027-03
  - `THM-012` (Universal, replaces `THM-001`), 3 series from 2027-10
- **Short history:** 68 test series have fewer than 24 months of history and 18 have fewer than 12.
- **EOL inside the window:** 156 test rows fall after the `EOL_Date` of `PTC-005` (2027-05), `PMP-003` (2027-08) or `THM-001` (2027-12). Their forecast should be 0.

### 4.4 sample_submission.csv

5 rows for one series (`BSS-001`, North America, 2026-11 to 2027-03), all with `Units_Sold_Forecast = 50`. It shows the format only. The real submission needs 58,219 rows in the key order of test.

### 4.5 sku_master.csv (product master)

**Columns:** `SKU_ID, Product_Family, Business_Unit, SKU_Description, Size_Class, Powertrain_Application, Launch_Date, EOL_Date, Replaces_SKU, Lifecycle_Status`.

- 601 rows, 601 unique SKUs (no duplicates). 598 appear in train; the other 3 are the planned launches above.
- Families: Hydraulic Systems 89, Electrical Assemblies 87, Chassis & Structural 87, Powertrain Components 87, Precision Machined Parts 87, Brake & Safety Systems 84, Thermal Management 80.
- Business units (5): each family maps to one BU. Advanced Manufacturing owns Chassis & Structural and Precision Machined Parts; Fluid Control Group owns Hydraulic Systems and Thermal Management.
- Powertrain application: Universal 440, ICE 93, EV 68. Electrical Assemblies has the most EV SKUs (22); Powertrain Components the most ICE SKUs (27).
- Size classes (5): Large 45 (126), Standard 25 (123), Compact 12 (122), Industrial 100 (118), Heavy-Duty 70 (112).
- Lifecycle status: Active 589, Discontinued 6, EOL Announced 3, Planned Launch 3. Statuses are consistent with the dates.
- `EOL_Date` is set for 9 SKUs (2021-06 to 2027-12); 6 are already past, 3 fall in the forecast window.
- `Replaces_SKU` is set for 9 SKUs, forming 9 one-step predecessor-successor pairs (no chains). The 6 discontinued SKUs stop selling exactly in their EOL month, which supports using predecessor history for successors.

**Contradictions with transactions.**

- `PMP-004` is listed under Business Unit "Power & Drive Systems", while its family (and all 524 of its dedup train rows) say "Advanced Manufacturing".
- `BSS-018` has `Launch_Date` 2025-06 but 15 rows with sales from 2025-02 to 2025-05.

### 4.6 inventory_stockouts.csv (supply-constrained months)

**Columns:** `Date, SKU_ID, Region, Requested_Units, Carried_In_Units, Shipped_Units, Backordered_Units, Lost_Units, Fill_Rate_Pct, Stockout_Days, Reason`.

- 5,830 rows, 520 SKUs, 6 regions, 94 months (2019-01 to 2026-10), no nulls and no duplicate keys.
- Reasons: Semiconductor allocation 4,314; Logistics delay 391; Supplier quality hold 381; Capacity constraint 377; Tooling breakdown 367.
- All 4,314 semiconductor rows are Electrical Assemblies (`ELA-*`) between 2021-03 and 2022-09, which matches event EV-019. This is why 2021 (2,198 rows) and 2022 (2,448 rows) dominate; other years have 152 to 264 rows.
- Totals: Requested 235,319; Shipped 140,554; Backordered 16,886; Lost 81,827.
- `Lost_Units = Requested + Carried_In - Shipped - Backordered` holds on every row.
- Back-orders chain correctly: for all 3,108 consecutive month pairs in the file, next month's `Carried_In_Units` equals this month's `Backordered_Units`. 315 rows have `Carried_In_Units > 0`.
- That chain only covers months where both sides are listed. Of the 1,321 rows with `Backordered_Units > 0`, only 251 have their next month in the file. The other 1,070 rows (13,617 back-ordered units) ship in a month that only train records; 1,037 of those next months have a train row. In them, train units exceed the series median by a median of 8, against a median back-order of 9, so the spillover sits in train.
- 825 rows have `Requested_Units = 0` and `Carried_In_Units = 0` (no order that month), so they carry no shortfall.
- `Fill_Rate_Pct` is unreliable: on the 5,005 rows where it can be computed, only 360 match `Shipped / (Requested + Carried_In)` within 0.15 percentage points. The file value is higher by a median 1.28 points. Use the unit columns instead.
- Link to train (canonical keys): 5,699 rows match a train row and 131 have no train row. On matched rows, `Shipped_Units` equals train `Units_Sold` 5,637 times and differs 62 times. Replacing shipped by requested on matched rows adds 92,725 units of demand.
- **Incompleteness:** the file has 4,314 ELA rows in the chip-shortage window, while train has 6,193 ELA series-months in the same window. Some constrained months are missing and must be inferred.

### 4.7 events_calendar.csv (known business events)

**Columns:** `Event_ID, Start_Date, End_Date, Scope_Type, Scope_Value, Event_Type, Description`.

- 68 events. Dates mix `YYYY-MM` (48 start dates) and `YYYY-MM-DD` (20 start dates). One event is open-ended (EV-052).
- Event types: Holiday 39, Price Change 11, Disruption 5, Customer Event 3, Corporate 2, System 2, Marketing 2, Announcement 1, Market Entry 1, Supply Constraint 1, Logistics 1.
- Scope types: Region 48, Global 15, Customer 3, Product_Family 1, Channel 1. Customer scope uses `Customer | Region` in `Scope_Value`.

Events that matter most for modelling:

| Event | When | Meaning for the model |
|---|---|---|
| Annual price increases | Every January: 2.0% (2019, 2020), 2.5% (2021), 5.0% (2022), 9.0% (2023), 4.5% (2024), 3.7% (2025, 2026), 4.5% (2027), 4.0% (2028) | Price feature; possible pre-buying in the months before large or announced increases |
| EV-009 to EV-013 COVID-19 lockdowns | 2020-02 to 2020-06 by region | Real demand drop; exclude or flag in training |
| EV-019 semiconductor shortage | 2021-03 to 2022-09, Electrical Assemblies | Supply constraint; correct to unconstrained demand |
| EV-024 MEA market entry | 2022-01 | Structural break, new series start |
| EV-027 6% raw-material surcharge | 2022-07 to 2022-12 | Explains price +6% in those months |
| EV-030 9% increase announced | 2022-11 | Pre-buying in 2022-11/12, dip in 2023-01 |
| EV-033 Latin America ERP migration | 2023-03 to 2023-05 | Rows exist (473 to 478 a month, as usual) but about 130 a month have null `Units_Sold` (392 in total, against about 6 a month otherwise), and 380 of them also have null revenue. Impute or mask these values; do not read them as zero |
| EV-038 Nexon strike, Europe | 2023-10 to 2023-11 | Real customer-specific dip |
| EV-039 Red Sea disruption, Export channel | 2024-01 to 2024-03 | Delayed export shipments |
| EV-052 Helios second Indian line | from 2025-09, open-ended | Permanent level shift for Helios in India |
| Holidays | Lunar New Year (APAC), Ramadan (MEA, moves each year), NA summer retooling (July), EU summer shutdowns (August) | Seasonal dips; Ramadan needs a moving-date feature |

Events touching the forecast window (10): EV-052 (Helios India, ongoing), EV-059 (4.5% increase, 2027-01), EV-060 and EV-066 (Lunar New Year 2027 and 2028), EV-061 and EV-067 (Ramadan 2027-02/03 and 2028-01/02), EV-062 (Orion Driveline North America retooling shutdown, 2027-07 to 2027-08), EV-063 (NA summer retooling 2027-07), EV-064 (EU summer shutdowns 2027-08), EV-065 (4.0% increase, 2028-01). EV-068 (EU shutdown 2028-08) is after the window. The PDF warns that "Not every event affects demand" but does not say which ones. Our judgement is that the 2019 catalogue rebrand, the 2023 APAC sales director appointment and the 2024 Hannover Messe are unlikely to move demand; test each event flag in the backtest rather than assume an effect.

### 4.8 macro_indicators.csv (economic drivers)

**Columns:** `Date, Year, Month` plus 8 indicators: `ISM_Manufacturing_PMI, Auto_Production_YoY_Pct, Vehicle_Inventory_Days, Raw_Material_Cost_Index, New_Vehicle_Orders_Index, Industrial_Util_Rate_Pct, Fuel_Price_Index, EV_Adoption_Index`.

- 114 rows but 113 distinct months, which is exactly 2019-01 to 2028-05 with no gaps. 2022-06 appears twice and the two rows are not identical.
- 5 single missing cells: 2019-07 `Vehicle_Inventory_Days`, 2020-09 `Fuel_Price_Index`, 2021-02 `Industrial_Util_Rate_Pct`, 2023-08 `New_Vehicle_Orders_Index`, 2024-11 `EV_Adoption_Index`.
- `ISM_Manufacturing_PMI` is 4.79 in 2023-05, a decimal-shift error (the series otherwise runs around 41 to 64).
- `Auto_Production_YoY_Pct` is stored as a fraction for all 12 months of 2019 (for example -0.015 instead of -1.5), and in percent from 2020 onward.
- Real shocks visible: PMI 41.1 in 2020-04; Auto production -45.4% in 2020-04 and +36.9% in 2021-05; New Vehicle Orders 60.1 in 2020-04; Utilisation 64.9% in 2020-04.
- The file covers the forecast window, so macro features at lag 0 or more are available for every test month. The PDF notes effects may lag by one or more months and differ by SKU.

---

## 5. Join map

```
                 sku_master (SKU_ID)
                   |  family, BU, powertrain, launch/EOL, Replaces_SKU
                   v
train (Date, SKU_ID, Region) <--- inventory_stockouts (Date, SKU_ID, Region)
   |      ^                         requested / shipped / back-ordered
   |      |
   |      +--- events_calendar: expand to months, match on Scope_Type
   |              Global -> all rows; Region -> Region; Product_Family -> family;
   |              Channel -> Sales_Channel; Customer -> Customer_Name + Region
   |      +--- macro_indicators (Date), with lags
   v
test (Date, SKU_ID, Region) ---> submission (Date, SKU_ID, Region, Units_Sold_Forecast)
```

All joins need canonical labels first. Train `SKU_ID`, `Region`, `Sales_Channel` and `Customer_Name` must be mapped to the clean values used in test and sku_master. Events with day-level dates should be converted to the months they overlap (and optionally the share of days in each month).

---

## 6. Data-quality issues found

Counts are on the raw file unless "dedup" is stated.

| # | Issue | File | Rows affected | Error or real? | Proposed action |
|---|---|---|---|---|---|
| 1 | Duplicate `Record_ID` (double loads) | train | 3,682 extra rows; 2,946 fully identical, 732 pairs differ in units | Error | Keep latest `Load_Timestamp` |
| 2 | Date in 6 formats: `YYYY-MM` 238,281; `YYYY/MM` 1,703; `YYYY-MM-DD` 1,672; `MM/YYYY` 1,623; `MM-YYYY` 1,621; `Mon YYYY` / `Mon-YYYY` 3,348 | train | 9,967 | Error | Parse all to month start |
| 3 | Date year 2062 instead of 2026 | train | 30 | Error | Set year to 2026 (Year column and load date agree) |
| 4 | `Month` column one month ahead of `Date` | train | 246 | Error | Rebuild Year/Month from Date |
| 5 | SKU_ID variants (lowercase, leading space, `_` or no hyphen, dropped leading zeros such as `BSS-38`) | train | 3,741 | Error | Canonicalise to `AAA-NNN`; 2,659 values become 598 |
| 6 | Region aliases and case (`APAC`, `EU`, `LATAM`, `NA`, `N. America`, `MEA`, `ME&A`, ...) | train | 6,199 | Error | Map to 6 regions |
| 7 | Region missing | train | 745 (737 dedup) | Error | The null-region rows are the in-series gaps. Match each row to the region series of the same SKU that has no row that month and sells to the same customer: 722 dedup rows match exactly one gap, 1 matches two, 14 match none. Fall back to the SKU + Customer modal region for the 15 leftovers (1 of them collides with an existing key and goes to the register). Do not use the mode as the main rule: it puts 178 rows on keys that already exist, and 177 of those have a unique gap match |
| 8 | Sales_Channel variants (`T1 Distributor`, `OEM Direct`, `After-market`, ...) | train | 3,745 | Error | Map to 4 channels |
| 9 | Customer_Name variants (case, double spaces, ` Inc.` suffix, typos such as `Slaris Automotive`) | train | 2,490 | Error | Fuzzy-map to 12 customers |
| 10 | Product_Family missing | train | 1,252 (1,228 dedup) | Error | Fill from sku_master; SKU prefix also maps 1:1 to family |
| 11 | SKU_Description missing | train | 996 (982 dedup) | Error | Fill from sku_master |
| 12 | Units_Sold missing or `-` | train | 3,362 null + 218 `-` (3,544 dedup) | Error / unknown | Treat as unknown, not zero. Reconstruct from revenue / price where both exist. 392 of the dedup rows are the Latin America ERP migration (EV-033, 2023-03 to 2023-05), and 380 of those also lack revenue, so they cannot be reconstructed: impute them from the series level or mask them in training and backtests. Without this, a naive sum shows a false Latin America dip in 2023-03 and 2023-04 |
| 13 | Units_Sold with thousands separator (`9,600`) | train | 44 | Error, mostly x100 (23) or x10 (15) inflated | Parse, then apply unit-scale fix |
| 14 | Units x100 (revenue implies normal units) | train | 63 (dedup) | Error | Divide units by 100 |
| 15 | Units x10 | train | 247 (dedup) | Error | Divide units by 10 |
| 16 | Unit price x100 (cents), revenue correct | train | 614 (dedup), all regions | Error | Divide price by 100 |
| 17 | Unit price and revenue both x10, India only | train | 385 (dedup) | Error (currency or scale) | Divide price and revenue by 10 |
| 18 | Revenue x10 with correct units and price | train | 375 (dedup) | Error | Recompute revenue = units x price |
| 19 | Europe prices 10% to 20% below other regions in 2022-01 to 2022-03 | train | 495 | Likely currency error (EUR stored as USD) | Replace with SKU-year USD price |
| 20 | Price 0 with units > 0 (revenue also 0) | train | 295 (dedup) | Error | Fill price from SKU-year list price |
| 21 | Revenue missing | train | 383 | Error | Recompute |
| 22 | Negative Units_Sold (all with negative revenue, size close to the series median) | train | 497 (491 dedup) | Likely sign error or reversal | Flag; test both abs() and drop in the backtest |
| 23 | Missing months inside a series | train | 1,678 series-months in 1,262 series; 956 in 809 series after region recovery (issue 7) | Mostly dropped regions (fixed by issue 7); the rest skipped orders or lost data | Do not fill with 0 by default; use the order cycle and events to decide |
| 24 | Price +6% July to December 2022 | train | 5,046 | Real (EV-027 surcharge) | Keep |
| 25 | Very large order with consistent revenue (`THM-044`, Latin America, 2021-03, 1,498 units vs median 53.5) | train | 1 | Real one-off order | Flag and cap or exclude from training |
| 26 | Stockout months: shipped below requested | stockouts | 5,830 listed, more missing | Real | Use `Requested_Units` as demand; subtract `Backordered_Units` from the next month's train units, whether or not that month is in the file |
| 27 | `Fill_Rate_Pct` does not match its formula | stockouts | 4,645 of 5,005 computable | Error | Recompute from units |
| 28 | Stockout file has rows with no train row | stockouts | 131 | Missing train rows | Use `Requested_Units` to create the row |
| 29 | Business unit of `PMP-004` | sku_master | 1 SKU, 524 train rows | Master error | Trust family mapping (Advanced Manufacturing) |
| 30 | `BSS-018` sold before its Launch_Date | sku_master vs train | 15 | Master error or early launch | Flag; keep sales, treat launch as 2025-02 |
| 31 | Duplicate month 2022-06 | macro | 2 rows | Error | Keep one (or average) and document |
| 32 | PMI 4.79 in 2023-05 | macro | 1 | Error (decimal shift) | Set to 47.9 or interpolate |
| 33 | Auto_Production_YoY_Pct as fraction in 2019 | macro | 12 | Error (unit) | Multiply by 100 |
| 34 | Missing indicator cells | macro | 5 | Error | Interpolate |
| 35 | Mixed date formats | events | 20 start dates with day precision | Format | Expand to months |

---

## 7. Workstreams and tiers

| Workstream | Core | Advanced | Expert |
|---|---|---|---|
| 1. Cleaning | Profile all files. Standardise labels and dates. De-duplicate. One clean row per Date-SKU-Region. | Reconcile units x price = revenue. Fix unit and currency errors. Handle missing rows vs zeros. Clean the indicators. | Tested, one-command pipeline. Machine-readable data-quality report. |
| 2. Anomalies | Flag outliers and separate errors from real events. Anomaly register. | Structural breaks, early buying before price rises, holidays, stockouts. Estimate unconstrained demand. | Ordering-cycle changes, customer switches, lost accounts. Master data vs transactions. |
| 3. Features & drivers | Calendar features, lags, rolling stats, intermittency class. | Which indicator leads which family, and at what lag. Event and lifecycle features. | Is the lag structure stable over time? The shift to EVs. |
| 4. Forecasting | 2 baselines + 1 better model, time-based backtest. | Intermittent-demand methods; a global ML model; rolling-origin backtest with a 19-month horizon. | New launches via Replaces_SKU, EOL, events in the window. P10/P50/P90. Forecasts that add up across the hierarchy. |
| 5. Dashboard | The 5 required views. | + 2 optional views. | + 4 optional views, deployed or polished. |

**Dashboard requirements.** One app with two parts, a training-data dashboard (cleaned history 2019-01 to 2026-10, including unconstrained demand) and a prediction dashboard (forecast 2026-11 to 2028-05 with P10/P50/P90 where available). Both share filters for family, SKU, region, channel and customer. History and forecast must appear on one continuous timeline with the forecast clearly marked. The app must run locally with documented setup and read from pipeline outputs, not typed-in numbers.

| Required view | Part | Must show |
|---|---|---|
| Executive overview | Both | Units and revenue trend from history into forecast; mix by family, region, channel; headline 19-month forecast |
| Data health | Training | Issues by type and file, rows affected, before vs after cleaning |
| Demand explorer | Training | Drill-down family, SKU, region, customer; seasonality, zero months, lifecycle |
| Anomaly monitor | Training | Flagged points on the time series with type, reason and action |
| Forecast & accuracy | Prediction | Forecast vs history; backtest WAPE and bias by family, region and horizon |

Optional views: macro lead/lag heatmap; what-if (for example PMI -3); procurement plan from P90; lifecycle (EOL and launches); stockouts and lost sales; planner exception list; data download.

---

## 8. Recommended approach

### 8.1 Cleaning pipeline (one command, tested)

1. Load all CSVs as strings with `keep_default_na=False` (pandas `read_csv(..., dtype=str, keep_default_na=False)`). With default settings the 207 `NA` (North America) region values become nulls. Convert empty strings to nulls explicitly afterwards.
2. Parse `Date` from all six formats; fix the 2062 rows; rebuild `Year` and `Month`.
3. Drop duplicate `Record_ID`s, keeping the latest `Load_Timestamp`.
4. Canonicalise `SKU_ID`, `Region`, `Sales_Channel` and `Customer_Name`. Fill `Product_Family`, `Business_Unit` and `SKU_Description` from sku_master (with the `PMP-004` BU corrected).
5. Recover missing regions by gap matching: for each null-region row, find the region series of the same SKU that has no row in that month and sells to the same customer. Assign it when exactly one series matches (722 rows). Fall back to the SKU + Customer modal region for the rest, and send any row that lands on an existing key to the anomaly register.
6. Parse `Units_Sold` (commas, `-`). Build a reference price per SKU-year (median of rows within plus or minus 3% of the mode), apply the 2022 H2 surcharge, then classify every row by the ratios price/reference and revenue/(units x price) into: OK, units x10, units x100, price x100, price and revenue x10 (India), revenue x10, EUR price (Europe Q1 2022), price missing. Fix each class with a rule and log it.
7. Build the full monthly grid per series from its first month (or launch) to 2026-10 (or EOL), after region recovery. Mark each grid cell as observed, zero order, unknown units (null `Units_Sold`, including the 392 EV-033 rows) or missing row. Do not convert unknown or missing to zero.
8. Clean macro: drop the duplicate 2022-06 row, rescale 2019 auto production, fix PMI 2023-05, interpolate 5 cells.
9. Expand events to a month x scope table.
10. Write `clean_sales.parquet`, `anomaly_register.csv` and `data_quality_report.json`, and add unit tests for each rule (for example: one row per key, units x price = revenue within 1%, no sales after EOL).

### 8.2 Unconstrained demand

- For months listed in the stockout file: `demand = Requested_Units`. This already excludes units carried in from the previous month.
- For every row with `Backordered_Units > 0`, remove the back-order from the following month. If that month is also in the file, the previous rule handles it (251 rows). If it is not (1,070 rows, 13,617 units), subtract `Backordered_Units` from the next month's train `Units_Sold`, floored at 0 (19 next-month rows have fewer units than the back-order; 33 next months have no train row, 16 of them because they fall after 2026-10). Otherwise the spillover stays in the target as false demand spikes.
- For constrained months missing from the file (mainly ELA in 2021-03 to 2022-09, EV-019): estimate demand from similar SKUs with stockout records, or from the series' own level before and after the shortage, and flag those months. A simpler option is to give these months a low sample weight in training.
- Treat COVID-19 months (2020-03 to 2020-08) as real but unrepeatable: keep them in history views and down-weight or mask them in training.

### 8.3 Anomaly handling

- Errors (issues 1 to 22, 27 to 35) are fixed in cleaning and listed in the register.
- Real events are flagged and modelled: pre-buying in 2022-11/12 and the 2023-01 dip; the MEA opening; the Nexon strike; the Red Sea export delay; the Helios India capacity step; customer switches (23 series); one-off large orders; holiday dips.
- Detect outliers per series with a robust z-score on log demand (median and MAD), then classify them using the error ratios and the events table before deciding fix vs keep.

### 8.4 Features

- Calendar: month, quarter, month-of-year seasonal index per family and region, holiday flags (Ramadan moves each year, so use the event dates).
- Lags and rolling stats on unconstrained demand: lags 1, 2, 3, 6, 12 (for a direct model, lags must be at least the horizon or be computed at the forecast origin), rolling mean, median and std over 3, 6 and 12 months, same month last year.
- Intermittency: zero share, ADI, CV squared, Syntetos-Boylan class, months since last order, detected order cycle (1, 2 or 3 months) and its phase.
- Price: list price, January price-change percent, a "large increase announced" flag for pre-buying.
- Macro: each indicator at lags 0 to 6. Estimate per family which indicator leads and at what lag (cross-correlation on detrended series), and check if the lag is stable across 2019 to 2022 vs 2023 to 2026.
- Events: active flags by scope; customer-level flags for Orion Driveline North America (2027-07/08) and Helios India.
- Lifecycle: months since launch, months to EOL, powertrain type, an EV-share trend, and predecessor demand for successors.
- Static: family, BU, size class, region, channel, customer, powertrain.

### 8.5 Models

1. **Baselines (Core):** seasonal naive (same month last year) and a 12-month moving average. Add Croston / SBA (TSB) for intermittent and lumpy series.
2. **Main model:** one global LightGBM (or similar gradient-boosting) model across all series on log1p or Tweedie target, trained on unconstrained demand. Use a direct multi-horizon setup (horizon 1 to 19 as a feature, features taken at the forecast origin) to avoid error feedback across 19 recursive steps.
3. **Intermittent series:** compare the global model with Croston/TSB per class in the backtest and pick per class, or blend.
4. **Cold start (10 series):** the predecessor's region series cannot be copied directly. In every region they share, the successor sells through a different channel and customer (for example `PMP-020` in India goes to Vantara Auto through Tier-1 Distributor, while `PMP-003` in India goes to Crestline Manufacturing through Direct OEM). Instead, take the predecessor's SKU-level volume and allocate it to the successor's series using family-region-channel demand shares, or fit a launch ramp curve on historical launches in the same family. Do not rely on one scale factor: in the 6 historical pairs, successor first-12-month volume divided by predecessor last-12-month volume ranges from 0.43 (`PTC-025` to `PTC-027`) to 1.74 (`PMP-017` to `PMP-018`). Successors launch 2 to 3 months before the predecessor's EOL, both in history and in the window, so taper the predecessor while the successor ramps to keep the family total smooth.
5. **EOL (156 rows):** set to 0 after `EOL_Date`. Consider a run-down before EOL, measured on the 6 historical discontinuations.
6. **Quantiles:** train LightGBM with quantile loss at 0.1, 0.5, 0.9, or derive intervals from backtest residuals by horizon. Submit P50 (rounded, clipped at 0).
7. **Hierarchy:** reconcile SKU-region forecasts to family and region totals (bottom-up or MinT), so the dashboard numbers add up.

### 8.6 Backtesting

- Rolling-origin with a 19-month horizon. For example, origins at 2023-03, 2023-10 and 2024-03, each forecasting 19 months, plus a final holdout 2025-04 to 2026-10.
- Score on unconstrained demand, excluding masked months.
- Report WAPE and bias overall and by family, region, horizon bucket and demand class. Store results as files that the dashboard reads.

### 8.7 Dashboard

Streamlit (or Dash) reading parquet/CSV outputs of the pipeline. Shared sidebar filters; Plotly charts with history and forecast on one axis and the forecast shaded. Build the 5 required views first, then add stockouts and lost sales, lifecycle, the macro lead/lag heatmap and the planner exception list, which reuse outputs already produced above.

---

## 9. Risks and open questions

- **Hidden metric.** The PDF names only WAPE and bias for backtests. If the hidden score is WAPE-like, high-volume series dominate; if it is a per-series average, small intermittent series matter more.
- **Error vs real.** Some calls are judgement: negative units (returns or sign errors), the Europe Q1 2022 prices (currency or discount), and whether a gap is a skipped order cycle or lost data. Document each decision in the register.
- **Incomplete stockouts.** Inferred unconstrained demand for unlisted months is an estimate; show its uncertainty.
- **Pre-buying in the window.** The 2027 increase (4.5%) equals the 2024 increase, which showed no pre-buy; the 2023 pre-buy followed a 9% announcement. Unless an announcement appears, do not add a pre-buy bump for 2026-11/12.
- **EV plateau.** `EV_Adoption_Index` flattens in 2027 to 2028. EV SKU growth may slow; avoid extrapolating the 2021 to 2025 growth rate.
- **Region recovery leftovers.** Gap matching assigns 722 of 737 null-region rows. The 15 others use the SKU + Customer mode, and 1 of them lands on an existing key. Do not sum such a row into the existing key: that double-counts the month. Register it and drop it or keep it out of training.
- **Value totals above** (annual units, EV/ICE split) are before unit-scale fixes and will move slightly after cleaning.

---

## 10. Suggested project layout and week plan

```
mks3/
  student_data/                 raw inputs (read-only)
  src/
    clean.py                    steps 8.1
    anomalies.py                register + unconstrained demand
    features.py
    models/ baselines.py, gbm.py, intermittent.py, coldstart.py
    backtest.py
    reconcile.py
  tests/                        pytest for cleaning rules
  outputs/
    clean_sales.parquet
    anomaly_register.csv
    data_quality_report.json
    backtest_metrics.csv
    forecast.parquet            P10/P50/P90
    submission.csv
  dashboard/app.py              Streamlit
  Makefile                      make pipeline / make dashboard
  README.md                     setup and run instructions
```

| Day | Work |
|---|---|
| 1 | Cleaning pipeline (8.1), data-quality report, unit tests. Core cleaning done. |
| 2 | Anomaly register, unconstrained demand, stockout and event joins. |
| 3 | Features, baselines (seasonal naive, moving average, Croston/TSB), backtest harness. First valid submission. |
| 4 | Global LightGBM, macro lead/lag analysis, intermittent-class selection. |
| 5 | Cold start, EOL, events in the window, quantiles, hierarchy reconciliation. Final submission. |
| 6 | Dashboard: 5 required views, then optional views. |
| 7 | Polish, README, re-run the pipeline end to end, check the submission (58,219 rows, integers, no blanks, non-negative). |
