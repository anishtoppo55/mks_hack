"""Build notebooks/02_cleaning.ipynb from cell definitions.

Same pattern as the audit builder: each code cell is preceded by a markdown cell
with **Purpose:** and **Result:**. Result text lives in results.py (RESULTS dict
keyed by cell id) so it can be filled in after a first execution.

Run from workspace root:
.venv/bin/python .agents/tasks/task-cleaning-notebook/build_cleaning_notebook.py
"""
import importlib.util
import os

import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
NB_PATH = os.path.join(ROOT, "notebooks", "02_cleaning.ipynb")

spec = importlib.util.spec_from_file_location("results", os.path.join(HERE, "results.py"))
results_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(results_mod)
RESULTS = results_mod.RESULTS

CELLS = []  # list of (kind, payload)


def md(text):
    CELLS.append(("md", text.strip("\n")))


def code(cell_id, purpose, source, heading=None):
    CELLS.append(("code", (cell_id, purpose.strip(), source.strip("\n"), heading)))


# ---------------------------------------------------------------------------
md("""
# 02 Data cleaning

**Goal:** turn the raw files in `student_data/` into clean tables that the next notebooks (03_eda, 04_features, 05_modeling) can trust. The main output is one row per month, SKU and region (`Date`, `SKU_ID`, `Region`) with two targets: `Units_Sold` (what was shipped and booked) and `Units_Demand` (unconstrained demand, business rule 7). Every change is written to an anomaly register, so each fix can be traced back to a raw row.

**Inputs:** `train.csv`, `test.csv` (clean reference labels), `sku_master.csv`, `inventory_stockouts.csv`, `macro_indicators.csv` and `events_calendar.csv` from `student_data/`. The checklist comes from `notebooks/audit.ipynb` (section 16) and the numbered issue table in `problem.md` (section 6, issues #1 to #35). Each register row carries that issue number in `Issue_ID`.

**Outputs:**

| File | Content |
|---|---|
| `data/processed/clean_monthly.parquet` | One row per Date, SKU_ID and Region, on a full monthly grid, with `Units_Sold`, `Units_Demand`, `Units_Status` (describes `Units_Sold`), `Demand_Status` (describes `Units_Demand`) and flag columns |
| `data/processed/sku_master_clean.parquet` | Product master with the two master-data fixes |
| `data/processed/stockouts_clean.parquet` | Stockout file with parsed dates and a recomputed fill rate |
| `data/processed/macro_clean.parquet` | One row per month, 2019-01 to 2028-05, no gaps |
| `data/processed/events_clean.parquet` | One row per event with parsed dates and split scope |
| `data/processed/events_monthly.parquet` | One row per event and month with the share of the month the event is active |
| `data/processed/anomaly_register.csv` | Every change or flag, one row per record and column |
| `reports/cleaning/cleaning_summary.csv` | One row per issue: audit count, rows changed or flagged, action |

**Order of the steps, and why it matters:**

1. **Dates first.** Every later step groups by month, and the duplicate check needs the authoritative `Date` (business rule 1).
2. **Duplicates next.** Dropping double loads before any other fix means we do not fix, count or log the same sale twice.
3. **Labels and master data.** Region recovery and price checks group by SKU, region and customer, so those labels must be clean first.
4. **Region recovery.** It needs clean SKU and customer labels to find the right series, and it must run before value fixes so price checks and stockout joins see the right region.
5. **Value fixes** (units, price, revenue). Demand correction compares train units with the stockout file, so the units must be correct first.
6. **Unconstrained demand** from the stockout file.
7. **Aggregation and the monthly grid last**, once every row is final.

Macro indicators and events are independent tables and are cleaned at the end.

**How to read it:** each code cell has a note above it. **Purpose** says what the cell does and why. **Result** says what the output showed when the notebook was last run. Every cleaning step is a function that takes a DataFrame and returns a new one (`df -> df`), and an assert cell after each step checks the result. If an assert fails, the notebook stops, so a fully executed notebook means every check passed.
""")

code("imports", """
Load the libraries, set display options, and define the input and output folders. The output folders are created if they do not exist. `FIRST_MONTH` and `LAST_MONTH` are the history window.
""", r'''
import os
import re
import difflib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 100)
pd.set_option("display.max_colwidth", 80)
pd.set_option("display.width", 200)

DATA_PATH = "../student_data/"
OUT_DATA = "../data/processed/"
OUT_REPORTS = "../reports/cleaning/"
os.makedirs(OUT_DATA, exist_ok=True)
os.makedirs(OUT_REPORTS, exist_ok=True)

FIRST_MONTH = pd.Timestamp("2019-01-01")
LAST_MONTH = pd.Timestamp("2026-10-01")
KEY = ["Date", "SKU_ID", "Region"]
''', heading="## 1. Setup")

code("load", """
Read every CSV as text (`dtype=str`) so pandas does not guess types and hide problems such as `9,600` or `-` in a number column. `keep_default_na=False` is important here: by default pandas reads the text `NA` as missing, but in this data `NA` is a region alias for North America (207 rows). After loading, cells that are empty or only spaces become real missing values (`NaN`). `train_raw` is kept untouched so we can compare before and after at the end.
""", r'''
FILES = {
    "train": "train.csv",
    "test": "test.csv",
    "sku": "sku_master.csv",
    "stockouts": "inventory_stockouts.csv",
    "macro": "macro_indicators.csv",
    "events": "events_calendar.csv",
}

raw = {}
for name, filename in FILES.items():
    df = pd.read_csv(os.path.join(DATA_PATH, filename), dtype=str, keep_default_na=False)
    raw[name] = df.replace(r"^\s*$", np.nan, regex=True)
    print(f"{name}: {df.shape[0]:,} rows, {df.shape[1]} columns")

train_raw = raw["train"].copy()
test = raw["test"]
print("\nRegion values equal to 'NA' (North America), kept as text:", (train_raw["Region"].str.strip() == "NA").sum())
print("Missing Region values (truly empty):", train_raw["Region"].isna().sum())
''')

# ---------------------------------------------------------------------------
code("issues", """
Define the issue list from `problem.md` section 6. Each issue has a number (`Issue_ID`), a short name, the file it affects, the count found by the audit (`Rows_Before`, raw rows unless the audit counted dedup rows) and a default category. The categories are `Data error` (fix it), `Real event` (keep the value, flag it), `Master data error` (fix the reference table) and `Unknown` (the true value cannot be known, so it is left missing). The register helpers below look up the issue name and category here, so each log call only needs the number.
""", r'''
ISSUES = pd.DataFrame([
    (1, "Duplicate Record_ID (double loads)", "train", 3682, "Data error"),
    (2, "Date in a non-standard format", "train", 9967, "Data error"),
    (3, "Date year 2062 instead of 2026", "train", 30, "Data error"),
    (4, "Month column one month ahead of Date", "train", 246, "Data error"),
    (5, "SKU_ID variant spelling", "train", 3741, "Data error"),
    (6, "Region alias or case variant", "train", 6199, "Data error"),
    (7, "Region missing", "train", 745, "Data error"),
    (8, "Sales_Channel variant spelling", "train", 3745, "Data error"),
    (9, "Customer_Name variant spelling", "train", 2490, "Data error"),
    (10, "Product_Family or Business_Unit missing or different from master", "train", 1252, "Data error"),
    (11, "SKU_Description missing or different from master", "train", 996, "Data error"),
    (12, "Units_Sold missing or '-'", "train", 3580, "Unknown"),
    (13, "Units_Sold with thousands separator", "train", 44, "Data error"),
    (14, "Units_Sold x100", "train", 75, "Data error"),
    (15, "Units_Sold x10", "train", 294, "Data error"),
    (16, "Unit price x100 (cents)", "train", 614, "Data error"),
    (17, "Unit price and revenue x10 (India)", "train", 385, "Data error"),
    (18, "Revenue does not match units x price", "train", 425, "Data error"),
    (19, "Europe price 10 to 20% low in 2022-Q1 (EUR stored as USD)", "train", 498, "Data error"),
    (20, "Price 0 with units > 0", "train", 295, "Data error"),
    (21, "Revenue missing", "train", 383, "Unknown"),
    (22, "Negative Units_Sold", "train", 497, "Data error"),
    (23, "Missing month inside a series", "train", 1678, "Unknown"),
    (24, "Price +6% in 2022-07 to 2022-12 (EV-027 surcharge)", "train", 13879, "Real event"),
    (25, "One-off large order (THM-044, Latin America, 2021-03)", "train", 1, "Real event"),
    (26, "Supply-constrained month (stockout)", "stockouts", 5830, "Real event"),
    (27, "Fill_Rate_Pct does not match its formula", "stockouts", 4645, "Data error"),
    (28, "Stockout row without usable train units", "stockouts", 131, "Data error"),
    (29, "PMP-004 Business_Unit wrong in sku_master", "sku_master", 1, "Master data error"),
    (30, "BSS-018 sold before its Launch_Date", "sku_master", 15, "Master data error"),
    (31, "Duplicate month 2022-06", "macro", 2, "Data error"),
    (32, "PMI 4.79 in 2023-05 (decimal shift)", "macro", 1, "Data error"),
    (33, "Auto_Production_YoY_Pct stored as a fraction in 2019", "macro", 12, "Data error"),
    (34, "Missing indicator cell", "macro", 5, "Data error"),
    (35, "Event date format (day precision or open-ended)", "events", 21, "Data error"),
], columns=["Issue_ID", "Issue", "File", "Rows_Before", "Category"]).set_index("Issue_ID")

display(ISSUES)
''', heading="## 2. Anomaly register")

code("register", """
Define the anomaly register and its two helpers. `log_changes` adds one register row per changed record, with the old and the new value. `log_flags` is for real events: the value is kept, so `Old_Value` and `New_Value` are the same and the action says what the flag means. Both helpers are vectorised (they build a small DataFrame in one go), so logging thousands of rows is fast. The register is stored per step, and each step function first clears its own entries with `reset_step`, so running a cell twice does not log the same change twice.
""", r'''
REGISTER_COLUMNS = ["File", "Record_ID", "Date", "SKU_ID", "Region", "Issue_ID", "Issue", "Category",
                    "Column", "Old_Value", "New_Value", "Action", "Step"]
register = {}


def reset_step(step):
    register[step] = []


def _as_text(values, n, date_format="%Y-%m-%d"):
    """Turn a scalar, list or Series into n strings; missing values become 'missing'."""
    if np.ndim(values) == 0:
        values = [values] * n
    s = pd.Series(values).reset_index(drop=True)
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.strftime(date_format).fillna("missing")
    if pd.api.types.is_float_dtype(s):
        s = s.round(4)
    return s.astype(object).where(s.notna(), "missing").astype(str)


def log_changes(rows, step, issue_id, column, old, new, action, category=None, file=None):
    """Append one register row per row of `rows` (a DataFrame subset). Returns the number of rows logged."""
    n = len(rows)
    if n == 0:
        return 0

    def from_rows(name):
        if name not in rows:
            return ["" for _ in range(n)]
        return _as_text(rows[name], n, date_format="%Y-%m")

    part = pd.DataFrame({
        "File": file or ISSUES.loc[issue_id, "File"],
        "Record_ID": from_rows("Record_ID"),
        "Date": from_rows("Date"),
        "SKU_ID": from_rows("SKU_ID"),
        "Region": from_rows("Region"),
        "Issue_ID": issue_id,
        "Issue": ISSUES.loc[issue_id, "Issue"],
        "Category": category or ISSUES.loc[issue_id, "Category"],
        "Column": column,
        "Old_Value": _as_text(old, n),
        "New_Value": _as_text(new, n),
        "Action": _as_text(action, n),
        "Step": step,
    })
    register.setdefault(step, []).append(part[REGISTER_COLUMNS])
    return n


def log_flags(rows, step, issue_id, column, action, category=None, file=None):
    """Register rows for kept values (real events): old and new value are the same."""
    return log_changes(rows, step, issue_id, column, rows[column], rows[column], action, category, file)


def register_frame():
    parts = [p for step_parts in register.values() for p in step_parts]
    if not parts:
        return pd.DataFrame(columns=REGISTER_COLUMNS)
    return pd.concat(parts, ignore_index=True)


def register_counts(step):
    """Rows logged by one step, by issue and action."""
    parts = register.get(step, [])
    if not parts:
        return pd.DataFrame(columns=["Issue_ID", "Action", "Rows"])
    return pd.concat(parts).groupby(["Issue_ID", "Action"]).size().rename("Rows").reset_index()
''')

# ---------------------------------------------------------------------------
code("dates_fn", """
Define the date step (issues #2, #3, #4). `parse_year_month` reads the six formats seen in the audit (`YYYY-MM`, `YYYY/MM`, `YYYY-MM-DD`, `MM/YYYY`, `MM-YYYY`, `Mon YYYY` / `Mon-YYYY`) with three regular expressions and returns the year and month. `parse_dates` then turns `Date` into a month-start timestamp, reads year 2062 as 2026 (the digits are swapped: the `Year` column says 2026 and the rows were loaded in 2026), and rebuilds `Year` and `Month` from `Date`, because `Date` is authoritative (business rule 1). It also parses `Load_Timestamp`, which the duplicate step needs.
""", r'''
MONTH_NUMBERS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}

DATE_FORMATS = {
    "YYYY-MM": r"\d{4}-\d{2}",
    "YYYY/MM": r"\d{4}/\d{1,2}",
    "YYYY-MM-DD": r"\d{4}-\d{2}-\d{2}",
    "MM/YYYY": r"\d{1,2}/\d{4}",
    "MM-YYYY": r"\d{1,2}-\d{4}",
    "Mon YYYY": r"[A-Za-z]{3} \d{4}",
    "Mon-YYYY": r"[A-Za-z]{3}-\d{4}",
}


def date_format_label(series):
    s = series.str.strip()
    label = pd.Series("other", index=series.index)
    for name, pattern in DATE_FORMATS.items():
        label = label.mask(s.str.fullmatch(pattern), name)
    return label


def parse_year_month(series):
    s = series.str.strip()
    year_first = s.str.extract(r"^(\d{4})[-/](\d{1,2})(?:-\d{1,2})?$")
    month_first = s.str.extract(r"^(\d{1,2})[-/](\d{4})$")
    month_name = s.str.extract(r"^([A-Za-z]{3})[ -](\d{4})$")
    year = year_first[0].fillna(month_first[1]).fillna(month_name[1]).astype(float)
    month = year_first[1].fillna(month_first[0]).astype(float)
    month = month.fillna(month_name[0].str.lower().map(MONTH_NUMBERS))
    return pd.DataFrame({"year": year, "month": month}, index=series.index)


def parse_dates(df):
    """Parse Date to month start, fix year 2062, rebuild Year/Month, parse Load_Timestamp."""
    step = "03 dates"
    reset_step(step)
    out = df.copy()
    raw_date = out["Date"]
    fmt = date_format_label(raw_date)
    parts = parse_year_month(raw_date)

    is_2062 = parts["year"] == 2062
    year = parts["year"].where(~is_2062, 2026)
    out["Date"] = pd.to_datetime(pd.DataFrame({"year": year, "month": parts["month"], "day": 1}), errors="coerce")
    new_text = out["Date"].dt.strftime("%Y-%m")

    non_standard = (fmt != "YYYY-MM") & ~is_2062
    log_changes(out[non_standard], step, 2, "Date", raw_date[non_standard], new_text[non_standard],
                "Parsed " + fmt[non_standard] + " to month start")
    log_changes(out[is_2062], step, 3, "Date", raw_date[is_2062], new_text[is_2062],
                "Year 2062 read as 2026 (Year column and load date say 2026)")

    old_year = pd.to_numeric(out["Year"], errors="coerce")
    old_month = pd.to_numeric(out["Month"], errors="coerce")
    out["Year"] = out["Date"].dt.year
    out["Month"] = out["Date"].dt.month
    year_diff = old_year != out["Year"]
    month_diff = old_month != out["Month"]
    log_changes(out[year_diff], step, 4, "Year", old_year[year_diff], out.loc[year_diff, "Year"], "Rebuilt from Date")
    log_changes(out[month_diff], step, 4, "Month", old_month[month_diff], out.loc[month_diff, "Month"], "Rebuilt from Date")

    out["Load_Timestamp"] = pd.to_datetime(out["Load_Timestamp"], format="%Y-%m-%d %H:%M:%S")
    return out
''', heading="## 3. Dates (issues #2, #3, #4)")

code("dates_apply", """
Apply the date step to the raw train table and show how many rows each format had and what the step logged.
""", r'''
sales_dated = parse_dates(train_raw)

print("Date formats in the raw file:")
print(date_format_label(train_raw["Date"]).value_counts().to_string())
display(register_counts("03 dates"))
''')

code("dates_assert", """
Check the date step: every date was read, the range is 2019-01 to 2026-10 with 94 distinct months, and `Year` and `Month` now agree with `Date`.
""", r'''
assert sales_dated["Date"].notna().all()
assert sales_dated["Date"].min() == FIRST_MONTH and sales_dated["Date"].max() == LAST_MONTH
assert sales_dated["Date"].nunique() == 94
assert (sales_dated["Date"].dt.day == 1).all()
assert (sales_dated["Year"] == sales_dated["Date"].dt.year).all()
assert (sales_dated["Month"] == sales_dated["Date"].dt.month).all()
assert sales_dated["Load_Timestamp"].notna().all()
print("Date checks passed:", sales_dated["Date"].min().date(), "to", sales_dated["Date"].max().date(),
      "|", sales_dated["Date"].nunique(), "months")
''')

# ---------------------------------------------------------------------------
code("dedup_fn", """
Define the duplicate step (issue #1). Business rule 2 says a repeated `Record_ID` is a double load, and the row with the latest `Load_Timestamp` wins. The function sorts by load time (stable sort, so ties keep file order), keeps the last row per Record_ID and logs every dropped row. Each dropped row is compared with the kept row so the register says whether it was an exact copy, differed only in load time, or had different units and revenue (a later correction).
""", r'''
def drop_duplicate_records(df):
    """Keep the latest Load_Timestamp per Record_ID; log every dropped row."""
    step = "04 duplicates"
    reset_step(step)
    ordered = df.sort_values("Load_Timestamp", kind="stable")
    is_dropped = ordered.duplicated("Record_ID", keep="last")
    dropped = ordered[is_dropped]
    out = ordered[~is_dropped].sort_index()

    kept = out.set_index("Record_ID").loc[dropped["Record_ID"]]
    compare_cols = [c for c in df.columns if c not in ["Record_ID", "Load_Timestamp"]]
    same = pd.DataFrame({
        c: (dropped[c].to_numpy() == kept[c].to_numpy()) | (dropped[c].isna().to_numpy() & kept[c].isna().to_numpy())
        for c in compare_cols
    }).all(axis=1).to_numpy()
    same_load = dropped["Load_Timestamp"].to_numpy() == kept["Load_Timestamp"].to_numpy()
    action = np.select(
        [same & same_load, same],
        ["Dropped exact copy", "Dropped older load (only Load_Timestamp differs)"],
        default="Dropped older load (units and revenue differ, later load kept)",
    )
    log_changes(dropped, step, 1, "Units_Sold", dropped["Units_Sold"], kept["Units_Sold"].to_numpy(), action)
    return out
''', heading="## 4. Duplicate records (issue #1)")

code("dedup_apply", """
Apply the duplicate step and count the dropped rows by type.
""", r'''
sales_dedup = drop_duplicate_records(sales_dated)
print(f"Rows: {len(sales_dated):,} -> {len(sales_dedup):,} ({len(sales_dated) - len(sales_dedup):,} dropped)")
display(register_counts("04 duplicates"))
''')

code("dedup_assert", """
Check that every Record_ID is now unique and that the row count matches the audit (244,566).
""", r'''
assert sales_dedup["Record_ID"].is_unique
assert len(sales_dedup) == 244_566
assert len(register_counts("04 duplicates")) == 3 and register_counts("04 duplicates")["Rows"].sum() == 3_682
print("Duplicate checks passed:", f"{len(sales_dedup):,} unique Record_IDs")
''')

# ---------------------------------------------------------------------------
code("labels_fn", """
Define the label functions (issues #5, #6, #8). The clean values come from `test.csv` (regions, channels, customers) and `sku_master.csv` (SKUs). `canon_sku` trims, upper-cases and rebuilds the `AAA-NNN` form with zero padding, so `bss-38`, `HYD_006` and `THM008` become `BSS-038`, `HYD-006` and `THM-008`. Regions and channels use explicit lookup tables (lower case, trimmed), built from the variants listed in the audit, so the learner can read every mapping. A value missing from a table is left as it is, so the assert cell catches it instead of hiding it.
""", r'''
TEST_REGIONS = sorted(test["Region"].unique())
TEST_CHANNELS = sorted(test["Sales_Channel"].unique())
TEST_CUSTOMERS = sorted(test["Customer_Name"].unique())
MASTER_SKUS = set(raw["sku"]["SKU_ID"])

REGION_ALIASES = {
    "india": "India",
    "asia pacific": "Asia Pacific", "asia-pacific": "Asia Pacific", "apac": "Asia Pacific",
    "europe": "Europe", "eu": "Europe",
    "latin america": "Latin America", "latin-america": "Latin America", "latam": "Latin America",
    "north america": "North America", "n. america": "North America", "na": "North America",
    "middle east & africa": "Middle East & Africa", "middle east and africa": "Middle East & Africa",
    "me&a": "Middle East & Africa", "mea": "Middle East & Africa",
}

CHANNEL_ALIASES = {
    "direct oem": "Direct OEM", "direct-oem": "Direct OEM", "oem direct": "Direct OEM",
    "tier-1 distributor": "Tier-1 Distributor", "tier 1 distributor": "Tier-1 Distributor",
    "t1 distributor": "Tier-1 Distributor",
    "aftermarket": "Aftermarket", "after-market": "Aftermarket",
    "export": "Export",
}


def canon_sku(series):
    s = series.str.strip().str.upper()
    parts = s.str.extract(r"^([A-Z]{3})[-_]?(\d{1,3})$")
    return (parts[0] + "-" + parts[1].str.zfill(3)).fillna(s)


def canon_region(series):
    s = series.str.strip()
    return s.str.lower().map(REGION_ALIASES).fillna(s)


def canon_channel(series):
    s = series.str.strip()
    return s.str.lower().map(CHANNEL_ALIASES).fillna(s)


print("Clean regions:", TEST_REGIONS)
print("Clean channels:", TEST_CHANNELS)
print("Clean customers:", TEST_CUSTOMERS)
''', heading="## 5. Labels and master data (issues #5, #6, #8, #9, #10, #11, #29)")

code("customer_map", """
Build the customer mapping (issue #9). Customer variants are case changes, double or missing spaces, an ` Inc.` suffix and one-letter typos (`Slaris Automotive`). Each raw name is reduced to a key: lower case, ` inc.` removed, and every character that is not a letter removed. If the key equals a clean customer's key, the match is exact. Otherwise `difflib.get_close_matches` finds the closest clean key (similarity at least 0.8). The full table of raw name, clean name, method and similarity is printed so every mapping can be checked by eye. We also check the gap between the best and second-best similarity: a large gap means no typo is close to two customers.
""", r'''
def customer_key(name):
    return re.sub(r"[^a-z]", "", name.lower().replace(" inc.", ""))


CUSTOMER_KEYS = {customer_key(c): c for c in TEST_CUSTOMERS}
mapping_rows = []
for raw_name in sales_dedup["Customer_Name"].dropna().unique():
    key = customer_key(raw_name)
    scores = sorted((difflib.SequenceMatcher(None, key, k).ratio(), k) for k in CUSTOMER_KEYS)[::-1]
    if key in CUSTOMER_KEYS:
        clean, method = CUSTOMER_KEYS[key], "exact after normalising"
    else:
        match = difflib.get_close_matches(key, list(CUSTOMER_KEYS), n=1, cutoff=0.8)
        clean, method = (CUSTOMER_KEYS[match[0]], "fuzzy match") if match else (raw_name, "no match")
    mapping_rows.append({"Raw": raw_name, "Clean": clean, "Method": method,
                         "Best_Similarity": round(scores[0][0], 3), "Second_Similarity": round(scores[1][0], 3)})

customer_mapping = pd.DataFrame(mapping_rows).sort_values(["Clean", "Method", "Raw"]).reset_index(drop=True)
CUSTOMER_MAP = dict(zip(customer_mapping["Raw"], customer_mapping["Clean"]))

print("Raw customer names:", len(customer_mapping), "| methods:", customer_mapping["Method"].value_counts().to_dict())
fuzzy = customer_mapping[customer_mapping["Method"] == "fuzzy match"]
print("Smallest best similarity among fuzzy matches:", fuzzy["Best_Similarity"].min(),
      "| largest second-best similarity:", fuzzy["Second_Similarity"].max())
print("\nFull mapping (raw names that change):")
print(customer_mapping[customer_mapping["Raw"] != customer_mapping["Clean"]].to_string(index=False))
''')

code("labels_apply_fn", """
Define `standardise_labels`, which applies the four label maps and logs each changed value. A value only counts as changed if the clean value differs from the raw text, so `India` with a trailing space is logged (it would not match in a join) but `India` is not.
""", r'''
def standardise_labels(df):
    """Canonical SKU_ID, Region, Sales_Channel and Customer_Name; log every changed value."""
    step = "05a labels"
    reset_step(step)
    out = df.copy()
    rules = [
        ("SKU_ID", canon_sku, 5, "Canonicalised to AAA-NNN"),
        ("Region", canon_region, 6, "Mapped alias or case variant to clean region"),
        ("Sales_Channel", canon_channel, 8, "Mapped variant to clean channel"),
        ("Customer_Name", lambda s: s.map(CUSTOMER_MAP), 9, "Mapped variant to clean customer"),
    ]
    for column, func, issue_id, action in rules:
        old = out[column]
        new = func(old)
        changed = old.notna() & (old != new)
        out[column] = new
        if column == "Customer_Name":
            method = old[changed].map(dict(zip(customer_mapping["Raw"], customer_mapping["Method"])))
            action = action + " (" + method + ")"
        log_changes(out[changed], step, issue_id, column, old[changed], new[changed], action)
    return out
''')

code("master_fn", """
Clean the product master and copy its attributes onto the sales rows (issues #10, #11, #29). In sku_master every family belongs to one business unit, except `PMP-004`, whose business unit says Power & Drive Systems while its family (Precision Machined Parts) and all its train rows say Advanced Manufacturing. `fix_sku_master` derives the business unit from the family (the most common one in the master) and corrects that SKU. It also parses `Launch_Date` and `EOL_Date` to timestamps. `fill_from_master` then overwrites `Product_Family`, `Business_Unit` and `SKU_Description` on every sales row with the master value. Only values that change are logged: a missing value filled, or a value that disagreed with the master.
""", r'''
def fix_sku_master(sku):
    """Strip text, parse dates, set Business_Unit from the family mapping (fixes PMP-004)."""
    step = "05b sku_master"
    reset_step(step)
    out = sku.copy()
    for col in out.columns:
        out[col] = out[col].str.strip()
    family_bu = out.groupby("Product_Family")["Business_Unit"].agg(lambda s: s.mode().iat[0])
    expected_bu = out["Product_Family"].map(family_bu)
    wrong_bu = out["Business_Unit"] != expected_bu
    log_changes(out[wrong_bu], step, 29, "Business_Unit", out.loc[wrong_bu, "Business_Unit"], expected_bu[wrong_bu],
                "Set to the family's business unit (train rows agree)", file="sku_master")
    out["Business_Unit"] = expected_bu
    for col in ["Launch_Date", "EOL_Date"]:
        out[col] = pd.to_datetime(out[col], format="%Y-%m")
    return out


def fill_from_master(df, master):
    """Overwrite family, business unit and description with the master value; log changes."""
    step = "05c master fill"
    reset_step(step)
    out = df.copy()
    lookup = master.set_index("SKU_ID")
    for column, issue_id in [("Product_Family", 10), ("Business_Unit", 10), ("SKU_Description", 11)]:
        old = out[column]
        new = out["SKU_ID"].map(lookup[column])
        was_missing = old.isna()
        differs = old.notna() & (old != new)
        log_changes(out[was_missing], step, issue_id, column, old[was_missing], new[was_missing], "Filled from sku_master")
        log_changes(out[differs], step, 29 if column == "Business_Unit" else issue_id, column,
                    old[differs], new[differs], "Overwritten with sku_master value")
        out[column] = new
    return out


sku_master_clean = fix_sku_master(raw["sku"])
display(register_counts("05b sku_master"))
''')

code("labels_apply", """
Run the label and master steps on the de-duplicated sales and show what was changed.
""", r'''
sales_labeled = fill_from_master(standardise_labels(sales_dedup), sku_master_clean)

display(register_counts("05a labels"))
display(register_counts("05c master fill"))
for col in ["SKU_ID", "Region", "Sales_Channel", "Customer_Name"]:
    print(f"{col}: {sales_dedup[col].nunique()} raw values -> {sales_labeled[col].nunique()} clean values")
''')

code("labels_assert", """
Check the labels: every SKU is in sku_master, every region is one of the 6 test regions or still missing (missing regions are recovered in the next step), every channel and customer is one of the clean test values, and family, business unit and description are never missing.
""", r'''
assert sales_labeled["SKU_ID"].isin(MASTER_SKUS).all()
assert sales_labeled["Region"].dropna().isin(TEST_REGIONS).all()
assert sales_labeled["Sales_Channel"].isin(TEST_CHANNELS).all()
assert sales_labeled["Customer_Name"].isin(TEST_CUSTOMERS).all()
assert sales_labeled[["Product_Family", "Business_Unit", "SKU_Description"]].notna().all().all()
assert (sku_master_clean.loc[sku_master_clean["SKU_ID"] == "PMP-004", "Business_Unit"] == "Advanced Manufacturing").all()
assert sku_master_clean.groupby("Product_Family")["Business_Unit"].nunique().max() == 1
print("Label checks passed | missing regions left for the next step:", sales_labeled["Region"].isna().sum())
''')

# ---------------------------------------------------------------------------
code("regions_fn", """
Define the region recovery (issue #7). A row with a missing region is not lost: it almost always fills a hole in one of the SKU's region series. For each SKU and region with a known region we take its span (first to last month) and list the months inside the span that have no row (the gaps). A missing-region row is matched to the gaps of the same SKU and month whose series sells to the same customer. When exactly one gap matches, that region is assigned. When there are zero or several matches, the fallback is the most common region for that SKU and customer. If the fallback lands on a key that already has a row (a collision), the recovered row is dropped and logged instead of being added to the confirmed row: the fallback is the least certain method, and summing the two would create a spike that no raw row shows. `expand_months` (one row per month of a span) is reused later for the monthly grid and the event calendar.
""", r'''
def month_number(dates):
    return dates.dt.year * 12 + dates.dt.month - 1


def month_start(numbers):
    numbers = np.asarray(numbers)
    return pd.to_datetime(pd.DataFrame({"year": numbers // 12, "month": numbers % 12 + 1, "day": 1}))


def expand_months(spans, start_col="Start", end_col="End"):
    """One row per month from start to end (inclusive) for every row of `spans`."""
    start = month_number(spans[start_col]).to_numpy()
    length = np.clip(month_number(spans[end_col]).to_numpy() - start + 1, 0, None)
    rows = np.repeat(np.arange(len(spans)), length)
    offset = np.arange(length.sum()) - np.repeat(np.cumsum(length) - length, length)
    out = spans.iloc[rows].drop(columns=[start_col, end_col]).reset_index(drop=True)
    out["Date"] = month_start(start[rows] + offset)
    return out


def recover_regions(df):
    """Assign a region to missing-region rows by gap matching, with an SKU + customer fallback."""
    step = "06 region recovery"
    reset_step(step)
    out = df.copy()
    known = out[out["Region"].notna()]
    missing = out[out["Region"].isna()]

    spans = known.groupby(["SKU_ID", "Region"])["Date"].agg(Start="min", End="max").reset_index()
    present = known[KEY].drop_duplicates()
    gaps = (expand_months(spans).merge(present, on=KEY, how="left", indicator=True)
            .query("_merge == 'left_only'").drop(columns="_merge"))
    series_customers = known[["SKU_ID", "Region", "Customer_Name"]].drop_duplicates()

    candidates = (missing[["Date", "SKU_ID", "Customer_Name"]].rename_axis("row").reset_index()
                  .merge(gaps, on=["Date", "SKU_ID"])
                  .merge(series_customers, on=["SKU_ID", "Region", "Customer_Name"]))
    n_matches = candidates.groupby("row").size().reindex(missing.index, fill_value=0)
    unique_match = candidates[candidates["row"].map(n_matches) == 1].set_index("row")["Region"]

    modal = known.groupby(["SKU_ID", "Customer_Name"])["Region"].agg(lambda s: s.mode().iat[0])
    leftover = missing.index.difference(unique_match.index)
    fallback = pd.Series(
        [modal.get((s, c), np.nan) for s, c in zip(missing.loc[leftover, "SKU_ID"], missing.loc[leftover, "Customer_Name"])],
        index=leftover, dtype=object,
    )
    new_region = pd.concat([unique_match, fallback]).reindex(missing.index)

    method = pd.Series("unique gap match", index=missing.index)
    method[n_matches == 0] = "fallback: SKU + customer modal region (no gap match)"
    method[n_matches > 1] = "fallback: SKU + customer modal region (" + n_matches[n_matches > 1].astype(str) + " gap matches)"
    method[new_region.isna()] = "no region found"

    assigned = missing.assign(Region=new_region)
    key_exists = pd.Series(pd.MultiIndex.from_frame(assigned[KEY]).isin(pd.MultiIndex.from_frame(present)),
                           index=missing.index)
    collision = key_exists & new_region.notna()
    method[collision] += "; key already has a row, dropped"

    out.loc[missing.index, "Region"] = new_region
    out["Region_Recovered"] = False
    keep = new_region.notna() & ~collision
    out.loc[missing.index, "Region_Recovered"] = keep
    recovered = missing.index[keep]
    log_changes(out.loc[recovered], step, 7, "Region", np.nan, new_region[recovered], method[recovered])

    collided = missing.index[collision]
    log_changes(out.loc[collided], step, 7, "Region", np.nan, new_region[collided],
                "Dropped: fallback region lands on a key that already has a row (" + method[collided] + ")")
    not_found = missing.index[new_region.isna()]
    log_changes(df.loc[not_found], step, 7, "Region", np.nan, np.nan, "Dropped: no region could be recovered")

    global region_dropped
    region_dropped = out.loc[collided]
    out = out.drop(index=not_found.union(collided))

    global region_methods, region_gaps
    region_methods = method.value_counts()
    region_gaps = gaps
    return out
''', heading="## 6. Region recovery (issue #7)")

code("regions_apply", """
Run the region recovery and compare the counts with `problem.md` (722 unique matches, 1 row with two matches, 14 with none, 15 fallbacks, 1 collision). We also count how many series gaps the recovered rows filled.
""", r'''
sales_regions = recover_regions(sales_labeled)

print("Missing-region rows:", sales_labeled["Region"].isna().sum())
print(region_methods.to_string())
filled = sales_regions[sales_regions["Region_Recovered"]][KEY].merge(region_gaps, on=KEY)
print(f"\nGaps inside series before recovery: {len(region_gaps):,} in {region_gaps.groupby(['SKU_ID', 'Region']).ngroups:,} series")
print(f"Gaps filled by recovered rows: {len(filled):,}")
print("Recovered rows per region:", sales_regions.loc[sales_regions["Region_Recovered"], "Region"].value_counts().to_dict())
''')

code("regions_assert", """
Check that no row is left without a region, that every region is a clean one, and that every Date-SKU-Region key now has exactly one row. Then show the dropped collision row next to the confirmed row it would have been added to, and the months around it.
""", r'''
assert sales_regions["Region"].notna().all()
assert sales_regions["Region"].isin(TEST_REGIONS).all()
assert not sales_regions.duplicated(KEY).any()
collisions = region_methods[region_methods.index.str.contains("dropped")].sum()
print("Keys with more than one row:", sales_regions.duplicated(KEY).sum(), "| collision rows dropped:", collisions)
assert len(region_dropped) == collisions
show_cols = ["Record_ID"] + KEY + ["Customer_Name", "Units_Sold", "Region_Recovered"]
display(region_dropped[show_cols].assign(Kept=False))
for _, r in region_dropped.iterrows():
    around = sales_regions[(sales_regions["SKU_ID"] == r["SKU_ID"]) & (sales_regions["Region"] == r["Region"])
                           & sales_regions["Date"].between(r["Date"] - pd.DateOffset(months=2), r["Date"] + pd.DateOffset(months=3))]
    display(around[show_cols].sort_values("Date").assign(Kept=True))
''')

# ---------------------------------------------------------------------------
code("numbers_parse", """
Parse the three number columns (issues #12, #13). Commas are thousands separators (`9,600` is 9600; these values are usually also inflated, which the scale checks below fix). A dash `-` means the value was not recorded, so it becomes missing, not 0 (business rule 3). The audit showed price and revenue read cleanly.
""", r'''
def parse_number(series):
    text = series.str.strip().str.replace(",", "", regex=False)
    return pd.to_numeric(text.replace("-", np.nan), errors="coerce")


def parse_numbers(df):
    """Units, price and revenue to float; log thousands separators and dashes."""
    step = "07a parse numbers"
    reset_step(step)
    out = df.copy()
    raw_units = out["Units_Sold"]
    has_comma = raw_units.str.contains(",", na=False)
    is_dash = raw_units.str.strip() == "-"
    for col in ["Units_Sold", "Unit_Price_USD", "Revenue_USD"]:
        out[col] = parse_number(out[col])
    log_changes(out[has_comma], step, 13, "Units_Sold", raw_units[has_comma], out.loc[has_comma, "Units_Sold"],
                "Removed thousands separator (scale checked later)")
    log_changes(out[is_dash], step, 12, "Units_Sold", raw_units[is_dash], np.nan, "Dash read as missing (unknown, not zero)")
    out["Units_Missing_Raw"] = out["Units_Sold"].isna()
    return out


sales_parsed = parse_numbers(sales_regions)
assert sales_parsed[["Unit_Price_USD"]].notna().all().all()
print(sales_parsed[["Units_Sold", "Unit_Price_USD", "Revenue_USD"]].isna().sum().rename("Missing").to_frame().T)
display(register_counts("07a parse numbers"))
''', heading="## 7. Units, price and revenue (issues #12 to #22, #24, #25)")

code("price_reference", """
Build a reference ("list") price per SKU and year. Business rule 4 says prices are per SKU, the same in every region, and change on 1 January, so the median price of an SKU in a year is a safe reference even with a few wrong rows. The only exception is the real 6% raw-material surcharge from July to December 2022 (EV-027): those months are left out of the 2022 median and the reference is multiplied by 1.06 for them. For SKUs launched in the second half of 2022 there is no January to June price, so their base is the July to December median divided by 1.06. Rows with price 0 are not prices (zero-unit rows always carry price 0) and are ignored.
""", r'''
SURCHARGE_START, SURCHARGE_END, SURCHARGE = pd.Timestamp("2022-07-01"), pd.Timestamp("2022-12-01"), 1.06


def surcharge_factor(dates):
    return np.where(dates.between(SURCHARGE_START, SURCHARGE_END), SURCHARGE, 1.0)


def build_price_reference(df):
    priced = df[df["Unit_Price_USD"] > 0]
    in_surcharge = priced["Date"].between(SURCHARGE_START, SURCHARGE_END)
    groups = [priced["SKU_ID"], priced["Date"].dt.year]
    base = priced["Unit_Price_USD"].where(~in_surcharge).groupby(groups).median()
    base_h2 = (priced["Unit_Price_USD"] / surcharge_factor(priced["Date"])).groupby(groups).median()
    reference = base.fillna(base_h2).rename("Base_Price_USD").rename_axis(["SKU_ID", "Year"]).reset_index()
    return reference, int(base.isna().sum())


def add_list_price(df, reference):
    """Attach List_Price_USD = SKU-year base price (x1.06 in 2022-07 to 2022-12)."""
    year = df["Date"].dt.year.rename("Year")
    base = (pd.DataFrame({"SKU_ID": df["SKU_ID"].to_numpy(), "Year": year.to_numpy()})
            .merge(reference, on=["SKU_ID", "Year"], how="left")["Base_Price_USD"].to_numpy())
    out = df.copy()
    out["List_Price_USD"] = (base * surcharge_factor(df["Date"])).round(2)
    return out


price_reference, n_h2_only = build_price_reference(sales_parsed)
sales_priced = add_list_price(sales_parsed, price_reference)
print(f"SKU-year reference prices: {len(price_reference):,} | SKU-years with no 2022-H1 price (H2 base used): {n_h2_only}")
assert sales_priced["List_Price_USD"].notna().all()
display(price_reference.head())
''')

code("classify", """
Classify every row by two ratios. `price / list price` finds price errors: about 100 means cents, about 10 means India's price and revenue are both x10, 0.8 to 0.9 in 2022-Q1 means a euro price stored as dollars. Then, using the corrected price, `revenue / (units x price)` finds unit and revenue errors: about 0.01 means units x100, about 0.1 means units x10, about 10 means revenue x10, any other value means revenue does not reconcile. A units x10 or x100 class also needs the units to be a multiple of 10 or 100, because a real inflated number keeps its trailing zeros. Rows with missing units are split into rebuildable (revenue and a price above 0 give a whole number) and not rebuildable. The table compares each class with the audit and with `problem.md`.
""", r'''
def classify_values(df):
    units, price, revenue, ref = df["Units_Sold"], df["Unit_Price_USD"], df["Revenue_USD"], df["List_Price_USD"]
    price = price.astype(float)  # float before mask(), so pandas does not downcast round results to int
    price_ratio = price / ref
    in_q1_2022 = df["Date"].between("2022-01-01", "2022-03-01")
    price_class = pd.Series(np.select(
        [price_ratio.between(50, 200), price_ratio.between(5, 20), price_ratio.between(0.8, 0.9) & in_q1_2022,
         (price == 0) & (units > 0)],
        ["price x100", "price and revenue x10 (India)", "EUR price (Europe 2022-Q1)", "price 0 with units > 0"],
        default="",
    ), index=df.index)

    # Price and revenue after the price fixes, used for the revenue ratio
    p2 = price.mask(price_class == "price x100", price / 100).mask(price_class.str.startswith("price and revenue"), price / 10)
    p2 = p2.mask(price_class.isin(["EUR price (Europe 2022-Q1)", "price 0 with units > 0"]), ref)
    r2 = revenue.mask(price_class.str.startswith("price and revenue"), revenue / 10)
    revenue_ratio = r2 / (units * p2)
    log_ratio = np.log10(revenue_ratio.where(revenue_ratio > 0))
    nearest = log_ratio.round()
    close = (log_ratio - nearest).abs() < 0.05
    rebuilt = r2 / p2
    rebuildable = units.isna() & r2.notna() & (p2 > 0) & ((rebuilt - rebuilt.round()).abs() < 0.01)

    value_class = np.select(
        [price_class != "",
         rebuildable,
         units.isna(),
         close & (nearest == -2) & (units % 100 == 0),
         close & (nearest == -1) & (units % 10 == 0),
         close & (nearest == 1),
         log_ratio.notna() & ((revenue_ratio - 1).abs() >= 0.01)],
        [price_class, "units missing, rebuildable", "units missing, not rebuildable", "units x100", "units x10",
         "revenue x10", "revenue mismatch (other factor)"],
        default="OK",
    )
    return pd.Series(value_class, index=df.index, name="Value_Class")


sales_classified = sales_priced.assign(Value_Class=classify_values(sales_priced))

EXPECTED = pd.DataFrame({
    "Audit": {"price x100": 614, "price and revenue x10 (India)": 385, "EUR price (Europe 2022-Q1)": 498,
              "price 0 with units > 0": 295, "units missing, rebuildable": 2545, "units missing, not rebuildable": 999,
              "units x100": 75, "units x10": 294, "revenue x10": 425, "revenue mismatch (other factor)": 89},
    "problem_md": {"price x100": 614, "price and revenue x10 (India)": 385, "EUR price (Europe 2022-Q1)": 495,
                   "price 0 with units > 0": 295, "units missing, rebuildable": 2545, "units missing, not rebuildable": np.nan,
                   "units x100": 63, "units x10": 247, "revenue x10": 375, "revenue mismatch (other factor)": np.nan},
})
class_counts = sales_classified["Value_Class"].value_counts().rename("Rows").to_frame().join(EXPECTED)
display(class_counts)
print("India x10 rows by region:", sales_classified.loc[sales_classified["Value_Class"].str.contains("India"), "Region"].value_counts().to_dict())
print("EUR rows by region:", sales_classified.loc[sales_classified["Value_Class"].str.startswith("EUR"), "Region"].value_counts().to_dict())
has_comma = sales_regions["Units_Sold"].str.contains(",", na=False)
print("Comma values by class:", sales_classified.loc[has_comma, "Value_Class"].value_counts().to_dict())
''')

code("fix_prices", """
Fix the four price classes (issues #16, #17, #19, #20), each in its own small function. Price x100: divide the price by 100 (revenue was already right). India x10: divide price and revenue by 10. Euro price in Europe 2022-Q1: use the dollar list price and recompute revenue, because the revenue was also in euros (revenue / (units x price) was 1 with the low price). Price 0 with units above 0: use the list price and recompute revenue (revenue was 0). Every changed cell is logged.
""", r'''
def fix_price_x100(df):
    step = "07b price x100"
    reset_step(step)
    out = df.copy()
    m = out["Value_Class"] == "price x100"
    new = (out.loc[m, "Unit_Price_USD"] / 100).round(2)
    log_changes(out[m], step, 16, "Unit_Price_USD", out.loc[m, "Unit_Price_USD"], new, "Divided by 100 (price in cents)")
    out.loc[m, "Unit_Price_USD"] = new
    return out


def fix_india_x10(df):
    step = "07c India x10"
    reset_step(step)
    out = df.copy()
    m = out["Value_Class"] == "price and revenue x10 (India)"
    for col in ["Unit_Price_USD", "Revenue_USD"]:
        new = (out.loc[m, col] / 10).round(2)
        log_changes(out[m], step, 17, col, out.loc[m, col], new, "Divided by 10 (price and revenue both x10)")
        out.loc[m, col] = new
    return out


def fix_eur_price(df):
    step = "07d EUR price"
    reset_step(step)
    out = df.copy()
    m = out["Value_Class"] == "EUR price (Europe 2022-Q1)"
    new_price = out.loc[m, "List_Price_USD"]
    new_revenue = (out.loc[m, "Units_Sold"] * new_price).round(2)
    log_changes(out[m], step, 19, "Unit_Price_USD", out.loc[m, "Unit_Price_USD"], new_price, "Replaced EUR price with USD list price")
    log_changes(out[m], step, 19, "Revenue_USD", out.loc[m, "Revenue_USD"], new_revenue, "Recomputed as units x USD price")
    out.loc[m, "Unit_Price_USD"] = new_price
    out.loc[m, "Revenue_USD"] = new_revenue
    return out


def fix_zero_price(df):
    step = "07e price 0"
    reset_step(step)
    out = df.copy()
    m = out["Value_Class"] == "price 0 with units > 0"
    new_price = out.loc[m, "List_Price_USD"]
    new_revenue = (out.loc[m, "Units_Sold"] * new_price).round(2)
    log_changes(out[m], step, 20, "Unit_Price_USD", out.loc[m, "Unit_Price_USD"], new_price, "Filled with SKU-year list price")
    log_changes(out[m], step, 20, "Revenue_USD", out.loc[m, "Revenue_USD"], new_revenue, "Recomputed as units x list price")
    out.loc[m, "Unit_Price_USD"] = new_price
    out.loc[m, "Revenue_USD"] = new_revenue
    return out


sales_price_fixed = (sales_classified.pipe(fix_price_x100).pipe(fix_india_x10)
                     .pipe(fix_eur_price).pipe(fix_zero_price))
for step in ["07b price x100", "07c India x10", "07d EUR price", "07e price 0"]:
    display(register_counts(step))
''')

code("fix_units", """
Fix the units (issues #12, #14, #15, #21). Missing units are rebuilt as revenue / price where that gives a whole number (`Units_Rebuilt` flag). The rest stay missing: business rule 3 says a missing value is not a zero. Two kinds of rows stay missing and get a flag so later notebooks can treat them on purpose: `Is_ERP_Migration` for Latin America rows in 2023-03 to 2023-05 whose units were lost in the ERP migration (EV-033), and `Likely_Zero_Order` for rows with price 0 and revenue 0, which is exactly how a zero-order row looks (every zero-unit row has price 0). Missing revenue (issue #21) cannot be recomputed because those rows also miss units, so it stays missing and is logged. Units x100 and x10 rows are divided back.
""", r'''
def rebuild_missing_units(df):
    step = "07f missing units"
    reset_step(step)
    out = df.copy()
    rebuild = out["Value_Class"] == "units missing, rebuildable"
    new_units = (out.loc[rebuild, "Revenue_USD"] / out.loc[rebuild, "Unit_Price_USD"]).round()
    log_changes(out[rebuild], step, 12, "Units_Sold", np.nan, new_units, "Rebuilt as revenue / price", category="Data error")
    out.loc[rebuild, "Units_Sold"] = new_units
    out["Units_Rebuilt"] = rebuild

    left = out["Units_Sold"].isna()
    out["Is_ERP_Migration"] = (left & (out["Region"] == "Latin America")
                               & out["Date"].between("2023-03-01", "2023-05-01"))
    out["Likely_Zero_Order"] = left & (out["Unit_Price_USD"] == 0) & (out["Revenue_USD"] == 0)
    action = np.select([out.loc[left, "Is_ERP_Migration"], out.loc[left, "Likely_Zero_Order"]],
                       ["Left missing; EV-033 ERP migration, mask or impute in modelling",
                        "Left missing; price 0 and revenue 0 look like a zero order"],
                       default="Left missing; revenue missing, cannot rebuild")
    log_changes(out[left], step, 12, "Units_Sold", np.nan, np.nan, action)
    rev_missing = out["Revenue_USD"].isna()
    log_changes(out[rev_missing], step, 21, "Revenue_USD", np.nan, np.nan, "Left missing; units also missing, cannot recompute")
    return out


def fix_unit_scale(df):
    step = "07g unit scale"
    reset_step(step)
    out = df.copy()
    for cls, factor, issue_id in [("units x100", 100, 14), ("units x10", 10, 15)]:
        m = out["Value_Class"] == cls
        new = out.loc[m, "Units_Sold"] / factor
        log_changes(out[m], step, issue_id, "Units_Sold", out.loc[m, "Units_Sold"], new,
                    f"Divided by {factor} (revenue / (units x price) was 1/{factor})")
        out.loc[m, "Units_Sold"] = new
    return out


sales_units_fixed = sales_price_fixed.pipe(rebuild_missing_units).pipe(fix_unit_scale)
for step in ["07f missing units", "07g unit scale"]:
    display(register_counts(step))
print("Units still missing:", sales_units_fixed["Units_Sold"].isna().sum(),
      "| ERP migration:", sales_units_fixed["Is_ERP_Migration"].sum(),
      "| likely zero order:", sales_units_fixed["Likely_Zero_Order"].sum())
''')

code("fix_revenue", """
Fix revenue and signs (issues #18, #22). For the revenue x10 rows and the rows where revenue matches no simple factor, the units are plausible and the price equals the list price, so revenue is the wrong field: it is recomputed as units x price. Negative units (all with negative revenue too) are most likely sign errors or reversals. They are made positive and flagged with `Was_Negative`, so the backtest can still test dropping them instead.
""", r'''
def fix_revenue(df):
    step = "07h revenue"
    reset_step(step)
    out = df.copy()
    for cls, action in [("revenue x10", "Recomputed as units x price (was x10)"),
                        ("revenue mismatch (other factor)", "Recomputed as units x price (did not reconcile)")]:
        m = out["Value_Class"] == cls
        new = (out.loc[m, "Units_Sold"] * out.loc[m, "Unit_Price_USD"]).round(2)
        log_changes(out[m], step, 18, "Revenue_USD", out.loc[m, "Revenue_USD"], new, action)
        out.loc[m, "Revenue_USD"] = new
    return out


def fix_negative_units(df):
    step = "07i negative units"
    reset_step(step)
    out = df.copy()
    m = out["Units_Sold"] < 0
    for col in ["Units_Sold", "Revenue_USD"]:
        log_changes(out[m], step, 22, col, out.loc[m, col], out.loc[m, col].abs(), "abs(), flagged Was_Negative; modelling can drop")
        out.loc[m, col] = out.loc[m, col].abs()
    out["Was_Negative"] = m
    return out


sales_values = sales_units_fixed.pipe(fix_revenue).pipe(fix_negative_units)
for step in ["07h revenue", "07i negative units"]:
    display(register_counts(step))
''')

code("flag_events", """
Flag the two real events in the values (issues #24, #25). They are not errors, so no value changes. `Is_Surcharge` marks rows from 2022-07 to 2022-12 whose price is about 6% above the base price (EV-027). `Is_One_Off_Order` marks the very large `THM-044` Latin America order in 2021-03: revenue matches units x price, so it is a real order, but it is far above the series' normal level and should be capped or left out of training. To show it is the outstanding case, the cell lists the rows with the highest units relative to their series median after all fixes.
""", r'''
def flag_value_events(df):
    step = "07j real events"
    reset_step(step)
    out = df.copy()
    base = out["List_Price_USD"] / surcharge_factor(out["Date"])
    out["Is_Surcharge"] = (out["Date"].between(SURCHARGE_START, SURCHARGE_END) & (out["Unit_Price_USD"] > 0)
                           & (out["Unit_Price_USD"] / base).between(1.03, 1.09))
    log_flags(out[out["Is_Surcharge"]], step, 24, "Unit_Price_USD", "Kept, flagged Is_Surcharge (EV-027 +6%)")

    out["Is_One_Off_Order"] = ((out["SKU_ID"] == "THM-044") & (out["Region"] == "Latin America")
                               & (out["Date"] == "2021-03-01"))
    log_flags(out[out["Is_One_Off_Order"]], step, 25, "Units_Sold", "Kept, flagged Is_One_Off_Order; cap or exclude in training")
    log_flags(out[out["Is_ERP_Migration"]], step, 12, "Units_Sold", "Flagged Is_ERP_Migration (EV-033)", category="Real event")
    return out


sales_values = flag_value_events(sales_values)
display(register_counts("07j real events"))

series_median = sales_values["Units_Sold"].where(sales_values["Units_Sold"] > 0).groupby(
    [sales_values["SKU_ID"], sales_values["Region"]]).transform("median")
top = sales_values.assign(Units_vs_Median=(sales_values["Units_Sold"] / series_median).round(1))
display(top.nlargest(5, "Units_vs_Median")[KEY + ["Units_Sold", "Unit_Price_USD", "Revenue_USD", "Units_vs_Median", "Is_One_Off_Order"]])
''')

code("values_assert", """
Check the value fixes: known units are whole and not negative; on every row with units above 0, revenue equals units x price within 1% and the price is within 0.8 to 1.25 of the list price; every zero-unit row has price 0; exactly one one-off order is flagged.
""", r'''
v = sales_values
known = v["Units_Sold"].notna()
assert (v.loc[known, "Units_Sold"] >= 0).all()
assert (v.loc[known, "Units_Sold"] % 1 == 0).all()
full = known & v["Revenue_USD"].notna() & (v["Units_Sold"] > 0)
rel_error = (v.loc[full, "Revenue_USD"] - v.loc[full, "Units_Sold"] * v.loc[full, "Unit_Price_USD"]).abs() / v.loc[full, "Revenue_USD"]
assert (rel_error < 0.01).all(), rel_error.max()
price_ratio = v.loc[v["Units_Sold"] > 0, "Unit_Price_USD"] / v.loc[v["Units_Sold"] > 0, "List_Price_USD"]
assert price_ratio.between(0.8, 1.25).all()
assert (v.loc[v["Units_Sold"] == 0, "Unit_Price_USD"] == 0).all()
assert v["Is_One_Off_Order"].sum() == 1
print(f"Value checks passed on {full.sum():,} rows | max revenue error {rel_error.max():.5%}",
      f"| price / list price from {price_ratio.min():.3f} to {price_ratio.max():.3f}")
''')

# ---------------------------------------------------------------------------
code("lifecycle", """
Check the product life cycle against the sales (issue #30). Business rule 5 says there are no sales before launch or after EOL. `BSS-018` has sales from 2025-02 while the master says launch 2025-06, so the sales are real and the launch date is wrong: the rows are kept and flagged `Is_Before_Launch`, and the cleaned master gets launch 2025-02. `fix_launch_dates` handles this generally: any SKU with units above 0 before its launch gets the first sales month as launch date.
""", r'''
def fix_launch_dates(sales, master):
    """Flag sales before Launch_Date and move Launch_Date to the first sales month."""
    step = "08 lifecycle"
    reset_step(step)
    out = sales.copy()
    launch = out["SKU_ID"].map(master.set_index("SKU_ID")["Launch_Date"])
    out["Is_Before_Launch"] = (out["Date"] < launch) & (out["Units_Sold"] > 0)
    log_flags(out[out["Is_Before_Launch"]], step, 30, "Units_Sold", "Kept, flagged Is_Before_Launch (early launch)")

    master_out = master.copy()
    first_sale = out[out["Is_Before_Launch"]].groupby("SKU_ID")["Date"].min()
    m = master_out["SKU_ID"].isin(first_sale.index)
    new_launch = master_out.loc[m, "SKU_ID"].map(first_sale)
    log_changes(master_out[m], step, 30, "Launch_Date", master_out.loc[m, "Launch_Date"], new_launch,
                "Launch_Date moved to first sales month", file="sku_master")
    master_out.loc[m, "Launch_Date"] = new_launch
    return out, master_out


sales_lifecycle, sku_master_clean = fix_launch_dates(sales_values, sku_master_clean)
print("Rows flagged before launch:", sales_lifecycle["Is_Before_Launch"].sum(),
      sales_lifecycle.loc[sales_lifecycle["Is_Before_Launch"], "SKU_ID"].value_counts().to_dict())
display(sku_master_clean[sku_master_clean["SKU_ID"] == "BSS-018"])

eol = sales_lifecycle["SKU_ID"].map(sku_master_clean.set_index("SKU_ID")["EOL_Date"])
after_eol = sales_lifecycle["Date"] > eol
print("Rows after EOL_Date:", after_eol.sum(), "| with units > 0:", (after_eol & (sales_lifecycle["Units_Sold"] > 0)).sum())
''', heading="## 8. Product life cycle (issue #30)")

code("lifecycle_assert", """
Check that no sale now falls before its (corrected) launch month or after its EOL month.
""", r'''
lc = sales_lifecycle.merge(sku_master_clean[["SKU_ID", "Launch_Date", "EOL_Date"]], on="SKU_ID")
assert not ((lc["Date"] < lc["Launch_Date"]) & (lc["Units_Sold"] > 0)).any()
assert not (lc["Date"] > lc["EOL_Date"]).any()
assert (sku_master_clean.loc[sku_master_clean["SKU_ID"] == "BSS-018", "Launch_Date"] == "2025-02-01").all()
print("Life-cycle checks passed")
''')

# ---------------------------------------------------------------------------
code("stockouts_clean", """
Clean the stockout file (issue #27). Dates become month starts and the unit columns become integers. `Fill_Rate_Pct` should equal `Shipped / (Requested + Carried_In) x 100`, but the audit found it off by more than 0.15 points on 4,645 of the 5,005 rows where it can be computed, so it is recomputed from the units wherever the denominator is above 0. Only changes larger than 0.15 points are logged; smaller differences are rounding. The `Lost_Units` identity is checked too.
""", r'''
STOCK_INT_COLS = ["Requested_Units", "Carried_In_Units", "Shipped_Units", "Backordered_Units", "Lost_Units", "Stockout_Days"]


def clean_stockouts(stk):
    step = "09a stockouts"
    reset_step(step)
    out = stk.copy()
    out["Date"] = pd.to_datetime(out["Date"].str.strip(), format="%Y-%m")
    out["SKU_ID"] = out["SKU_ID"].str.strip()
    out["Region"] = out["Region"].str.strip()
    out[STOCK_INT_COLS] = out[STOCK_INT_COLS].astype(int)
    out["Fill_Rate_Pct"] = out["Fill_Rate_Pct"].astype(float)

    denominator = out["Requested_Units"] + out["Carried_In_Units"]
    recomputed = out["Shipped_Units"] / denominator.where(denominator > 0) * 100
    changed = recomputed.notna() & ((out["Fill_Rate_Pct"] - recomputed).abs() > 0.15)
    recomputed = recomputed.round(2)
    log_changes(out[changed], step, 27, "Fill_Rate_Pct", out.loc[changed, "Fill_Rate_Pct"], recomputed[changed],
                "Recomputed as Shipped / (Requested + Carried_In) x 100")
    out["Fill_Rate_Pct"] = recomputed.fillna(out["Fill_Rate_Pct"])
    return out


stockouts_clean = clean_stockouts(raw["stockouts"])
lost_ok = (stockouts_clean["Lost_Units"] == stockouts_clean["Requested_Units"] + stockouts_clean["Carried_In_Units"]
           - stockouts_clean["Shipped_Units"] - stockouts_clean["Backordered_Units"])
assert lost_ok.all()
assert not stockouts_clean.duplicated(KEY).any()
assert stockouts_clean["SKU_ID"].isin(MASTER_SKUS).all() and stockouts_clean["Region"].isin(TEST_REGIONS).all()
display(register_counts("09a stockouts"))
print("Rows:", len(stockouts_clean), "| Lost_Units identity holds on all rows | months:",
      stockouts_clean["Date"].min().date(), "to", stockouts_clean["Date"].max().date())
''', heading="## 9. Stockouts and unconstrained demand (issues #26, #27, #28)")

code("demand_fn", """
Define the unconstrained-demand correction (business rule 7, problem.md section 8.2). `Units_Demand` starts equal to `Units_Sold`. Then: (1) on stockout months whose train units are missing, the units are filled from `Shipped_Units` (issue #28); (2) on every stockout month `Units_Demand = Requested_Units`, the units customers asked for that month (it excludes back-orders carried in); (3) stockout months with no train row get a new row (`Source = 'stockout_only'`) with units = shipped, demand = requested, and the customer and channel of the nearest month in the same series; (4) back-orders ship the next month and inflate it, so when that next month is not in the stockout file, `Backordered_Units` is subtracted from its demand, floored at 0 (when the next month is in the file, rule 2 already uses its requested units). Finally `Possible_Constraint` flags Electrical Assemblies months in the chip shortage (EV-019, 2021-03 to 2022-09) that the stockout file does not list, because the file is known to be incomplete. Their values are not changed.
""", r'''
def apply_unconstrained_demand(sales, stk, reference, master):
    step = "09b demand"
    reset_step(step)
    out = sales.reset_index(drop=True)
    out["Source"] = "train"
    out["Units_Demand"] = out["Units_Sold"]
    stk_cols = KEY + ["Requested_Units", "Shipped_Units", "Backordered_Units"]

    # Match stockout rows to sales rows (each stockout key must hit at most one sales row)
    matched = out[KEY].reset_index().merge(stk[stk_cols], on=KEY)
    assert not matched.duplicated(KEY).any(), "a stockout key matches more than one sales row"
    idx = matched["index"].to_numpy()

    # (1) missing train units on a stockout month: use shipped units
    fill = out.loc[idx, "Units_Sold"].isna().to_numpy()
    rows_fill = idx[fill]
    shipped = matched.loc[fill, "Shipped_Units"].to_numpy().astype(float)
    log_changes(out.loc[rows_fill], step, 28, "Units_Sold", np.nan, shipped, "Filled from stockout Shipped_Units")
    out.loc[rows_fill, "Units_Sold"] = shipped
    new_price = out.loc[rows_fill, "List_Price_USD"].where(out.loc[rows_fill, "Units_Sold"] > 0, 0.0)
    new_revenue = (out.loc[rows_fill, "Units_Sold"] * new_price).round(2)
    log_changes(out.loc[rows_fill], step, 28, "Revenue_USD", out.loc[rows_fill, "Revenue_USD"], new_revenue,
                "Recomputed as shipped units x list price")
    out.loc[rows_fill, "Unit_Price_USD"] = new_price
    out.loc[rows_fill, "Revenue_USD"] = new_revenue
    out.loc[rows_fill, ["Is_ERP_Migration", "Likely_Zero_Order"]] = False
    out["Units_From_Stockout"] = False
    out.loc[rows_fill, "Units_From_Stockout"] = True

    # (2) demand = requested units on stockout months
    requested = matched["Requested_Units"].to_numpy().astype(float)
    log_changes(out.loc[idx], step, 26, "Units_Demand", out.loc[idx, "Units_Sold"], requested,
                "Units_Demand set to Requested_Units (stockout month)")
    out.loc[idx, "Units_Demand"] = requested
    out["Is_Stockout"] = False
    out.loc[idx, "Is_Stockout"] = True

    # (3) stockout months with no train row: create the row
    keys_in_sales = pd.MultiIndex.from_frame(out[KEY])
    new = stk[~pd.MultiIndex.from_frame(stk[KEY]).isin(keys_in_sales)][stk_cols].copy()
    nearest = pd.merge_asof(
        new.sort_values("Date"), out[KEY + ["Customer_Name", "Sales_Channel"]].sort_values("Date"),
        on="Date", by=["SKU_ID", "Region"], direction="nearest")
    lookup = master.set_index("SKU_ID")
    new_rows = pd.DataFrame({
        "Record_ID": np.nan, "Date": nearest["Date"], "Year": nearest["Date"].dt.year, "Month": nearest["Date"].dt.month,
        "SKU_ID": nearest["SKU_ID"], "Region": nearest["Region"],
        "Product_Family": nearest["SKU_ID"].map(lookup["Product_Family"]),
        "Business_Unit": nearest["SKU_ID"].map(lookup["Business_Unit"]),
        "SKU_Description": nearest["SKU_ID"].map(lookup["SKU_Description"]),
        "Customer_Name": nearest["Customer_Name"], "Sales_Channel": nearest["Sales_Channel"],
        "Units_Sold": nearest["Shipped_Units"].astype(float), "Units_Demand": nearest["Requested_Units"].astype(float),
        "Source": "stockout_only", "Is_Stockout": True, "Units_From_Stockout": True, "Value_Class": "OK",
    })
    new_rows = add_list_price(new_rows, reference)
    new_rows["Unit_Price_USD"] = new_rows["List_Price_USD"].where(new_rows["Units_Sold"] > 0, 0.0)
    new_rows["Revenue_USD"] = (new_rows["Units_Sold"] * new_rows["Unit_Price_USD"]).round(2)
    log_changes(new_rows, step, 28, "Units_Sold", np.nan, new_rows["Units_Sold"],
                "Created row from stockout file (units = shipped, demand = requested)")
    out = pd.concat([out, new_rows], ignore_index=True)
    bool_cols = [c for c in out.columns if c.startswith(("Is_", "Was_", "Units_Rebuilt", "Region_Recovered",
                                                         "Likely_", "Units_From", "Units_Missing"))]
    for col in bool_cols:
        out[col] = out[col].eq(True)

    # (4) back-order spillover into a next month that is not in the stockout file
    bo = stk[stk["Backordered_Units"] > 0][KEY + ["Backordered_Units"]].copy()
    bo["Date"] = bo["Date"] + pd.offsets.MonthBegin(1)
    in_file = pd.MultiIndex.from_frame(bo[KEY]).isin(pd.MultiIndex.from_frame(stk[KEY]))
    bo_out = bo[~in_file]
    target = out[KEY].reset_index().merge(bo_out, on=KEY)
    assert not target.duplicated(KEY).any()
    t_idx = target["index"].to_numpy()
    old = out.loc[t_idx, "Units_Demand"].to_numpy()
    new_demand = np.maximum(old - target["Backordered_Units"].to_numpy(), 0)
    has_value = ~np.isnan(old)
    log_changes(out.loc[t_idx[has_value]], step, 26, "Units_Demand", old[has_value], new_demand[has_value],
                np.where(old[has_value] < target["Backordered_Units"].to_numpy()[has_value],
                         "Subtracted previous month back-order, floored at 0",
                         "Subtracted previous month back-order"))
    out.loc[t_idx, "Units_Demand"] = new_demand
    out["Backorder_Adjusted"] = False
    out.loc[t_idx[has_value], "Backorder_Adjusted"] = True

    # Electrical Assemblies chip shortage months not listed in the stockout file
    out["Possible_Constraint"] = ((out["Product_Family"] == "Electrical Assemblies")
                                  & out["Date"].between("2021-03-01", "2022-09-01") & ~out["Is_Stockout"])
    log_flags(out[out["Possible_Constraint"]], step, 26, "Units_Sold",
              "Flagged Possible_Constraint (EV-019, not in stockout file); no value change")

    global demand_stats
    demand_stats = {
        "stockout rows matched to a sales row": len(matched),
        "  of which train units missing, filled from shipped": int(fill.sum()),
        "stockout rows with no sales row (new rows)": len(new_rows),
        "back-ordered rows": int((stk["Backordered_Units"] > 0).sum()),
        "  next month in stockout file": int(in_file.sum()),
        "  next month not in file": len(bo_out),
        "    next month has a sales row, demand reduced": int(has_value.sum()),
        "    next month sales row with unknown units": int((~has_value).sum()),
        "    next month has no sales row": len(bo_out) - len(target),
        "      of which after 2026-10": int((bo_out["Date"] > LAST_MONTH).sum()),
        "    floored at 0": int((has_value & (old < target["Backordered_Units"].to_numpy())).sum()),
        "back-ordered units removed": float(np.nansum(old - new_demand)),
        "Possible_Constraint rows": int(out["Possible_Constraint"].sum()),
    }
    return out
''')

code("demand_apply", """
Run the demand correction and show its counts, then compare them with `problem.md` (131 stockout rows without usable train units, 1,070 back-ordered rows whose next month is not in the file, 19 floored, 33 next months without a train row, 16 of them after 2026-10).
""", r'''
sales_demand = apply_unconstrained_demand(sales_lifecycle, stockouts_clean, price_reference, sku_master_clean)
display(pd.Series(demand_stats, name="Value").to_frame())
display(register_counts("09b demand"))
print(f"Units_Sold total: {sales_demand['Units_Sold'].sum():,.0f} | Units_Demand total: {sales_demand['Units_Demand'].sum():,.0f}")
''')

code("demand_assert", """
Check the demand step: demand is never negative, every stockout key now has a sales row, and the new rows have clean labels. On stockout months the check is split in two. Where requested is at least shipped, demand must be at least the shipped units. Where requested is below shipped, part of the shipment was back-orders carried in from the month before, so demand (requested) is below units sold on purpose; we count these rows instead of asserting on them.
""", r'''
d = sales_demand
assert (d["Units_Demand"].dropna() >= 0).all()
stock = d[d["Is_Stockout"]].merge(stockouts_clean[KEY + ["Requested_Units", "Shipped_Units"]], on=KEY)
check = stock[stock["Requested_Units"] >= stock["Shipped_Units"]]
print("Stockout rows with Requested >= Shipped:", len(check),
      "| of which train units exceed requested (train and stockout file disagree):",
      (check["Units_Demand"] < check["Units_Sold"]).sum())
carried = stock[stock["Requested_Units"] < stock["Shipped_Units"]]
print("Stockout rows with Requested < Shipped (carried-in back-orders shipped):", len(carried),
      "| of which demand below units sold:", (carried["Units_Demand"] < carried["Units_Sold"]).sum())
assert (check["Units_Demand"] >= check["Shipped_Units"]).all()
assert pd.MultiIndex.from_frame(stockouts_clean[KEY]).isin(pd.MultiIndex.from_frame(d[KEY])).all()
assert d["Customer_Name"].isin(TEST_CUSTOMERS).all() and d["Sales_Channel"].isin(TEST_CHANNELS).all()
assert d.loc[d["Units_Sold"].notna() & ~d["Backorder_Adjusted"] & ~d["Is_Stockout"], "Units_Demand"].equals(
    d.loc[d["Units_Sold"].notna() & ~d["Backorder_Adjusted"] & ~d["Is_Stockout"], "Units_Sold"])
print("Demand checks passed")
''')

# ---------------------------------------------------------------------------
code("aggregate", """
Aggregate to one row per Date, SKU_ID and Region (problem.md 8.1, step 7). Units, demand and revenue are summed with `min_count=1`, so a key whose rows are all missing stays missing instead of becoming 0. Customer, channel and the value class come from the row with the most units. Flags are true if any row of the key has the flag. `n_source_rows` counts the rows behind each key; it should be 1 everywhere, because duplicates were dropped in section 4 and the region collision was dropped in section 6. `Unit_Price_USD` is revenue / units where units are above 0, otherwise the list price.
""", r'''
FLAG_COLS = ["Region_Recovered", "Units_Missing_Raw", "Units_Rebuilt", "Is_ERP_Migration", "Likely_Zero_Order",
             "Was_Negative", "Is_Surcharge", "Is_One_Off_Order", "Is_Before_Launch", "Units_From_Stockout",
             "Is_Stockout", "Backorder_Adjusted", "Possible_Constraint"]
TEXT_COLS = ["Product_Family", "Business_Unit", "SKU_Description", "Customer_Name", "Sales_Channel", "Source", "Value_Class"]


def aggregate_to_key(df):
    ordered = df.sort_values("Units_Sold", ascending=False, na_position="last", kind="stable")
    g = ordered.groupby(KEY, sort=True)
    out = pd.concat([
        g[["Units_Sold", "Units_Demand", "Revenue_USD"]].sum(min_count=1),
        g["List_Price_USD"].first(),
        g[TEXT_COLS].first(),
        g[FLAG_COLS].any(),
        g.size().rename("n_source_rows"),
    ], axis=1).reset_index()
    out["Unit_Price_USD"] = (out["Revenue_USD"] / out["Units_Sold"]).where(out["Units_Sold"] > 0, out["List_Price_USD"]).round(2)
    return out


clean_keys = aggregate_to_key(sales_demand)
print(f"Rows: {len(sales_demand):,} -> keys: {len(clean_keys):,}")
print("Keys built from more than one row:", (clean_keys["n_source_rows"] > 1).sum())
assert not clean_keys.duplicated(KEY).any()
assert np.isclose(clean_keys["Units_Sold"].sum(), sales_demand["Units_Sold"].sum())
''', heading="## 10. One row per Date, SKU and Region, and the monthly grid (issue #23)")

code("grid", """
Build the full monthly grid. Every SKU-region series runs from its first month to 2026-10, or to the SKU's EOL month if that is earlier. A month with no row is added with missing units: business rule 3 says a missing row is not a zero, so it is not filled with 0. `Units_Status` tells the next notebooks what each `Units_Sold` cell is: `observed` (units above 0), `zero_order` (units 0, nothing shipped), `unknown_units` (the row exists but units are missing) or `missing_row` (added by the grid). `Demand_Status` uses the same four values for `Units_Demand`, the training target. The two differ on stockout months where nothing shipped but customers asked for units, and on months whose demand dropped to 0 after removing the previous month's back-order. Use `Demand_Status` for anything built on the target (zero-order masks, intermittency classes, months since last order). Customer and channel for added months come from the nearest earlier month of the same series (or the next one). `Is_COVID` flags 2020-03 to 2020-08, a real but unrepeatable dip.
""", r'''
def build_monthly_grid(keys, master, reference):
    step = "10 grid"
    reset_step(step)
    spans = keys.groupby(["SKU_ID", "Region"])["Date"].agg(Start="min", Last="max").reset_index()
    eol = spans["SKU_ID"].map(master.set_index("SKU_ID")["EOL_Date"])
    spans["End"] = eol.where(eol < LAST_MONTH, LAST_MONTH).fillna(LAST_MONTH)
    grid = (expand_months(spans).merge(keys, on=KEY, how="left")
            .sort_values(["SKU_ID", "Region", "Date"]).reset_index(drop=True))
    added = grid["n_source_rows"].isna()

    lookup = master.set_index("SKU_ID")
    for col in ["Product_Family", "Business_Unit", "SKU_Description"]:
        grid[col] = grid["SKU_ID"].map(lookup[col])
    for col in ["Customer_Name", "Sales_Channel"]:
        grid[col] = grid.groupby(["SKU_ID", "Region"])[col].ffill()
        grid[col] = grid.groupby(["SKU_ID", "Region"])[col].bfill()
    grid = add_list_price(grid.drop(columns="List_Price_USD"), reference)
    for col in FLAG_COLS:
        grid[col] = grid[col].eq(True)
    grid["n_source_rows"] = grid["n_source_rows"].fillna(0).astype(int)
    grid["Source"] = grid["Source"].fillna("grid")
    grid["Value_Class"] = grid["Value_Class"].fillna("")
    grid["Units_Status"] = np.select(
        [added, grid["Units_Sold"].isna(), grid["Units_Sold"] == 0],
        ["missing_row", "unknown_units", "zero_order"], default="observed")
    grid["Demand_Status"] = np.select(
        [added, grid["Units_Demand"].isna(), grid["Units_Demand"] == 0],
        ["missing_row", "unknown_units", "zero_order"], default="observed")
    grid["Is_COVID"] = grid["Date"].between("2020-03-01", "2020-08-01")
    grid["Year"] = grid["Date"].dt.year
    grid["Month"] = grid["Date"].dt.month

    position = pd.Series(np.where(grid["Date"] > grid["Last"], "after the last observed month, before 2026-10 or EOL",
                                  "inside the series span"), index=grid.index)
    log_changes(grid[added], step, 23, "Units_Sold", np.nan, np.nan,
                "Added grid row, units left missing (" + position[added] + ")")

    columns = ["Date", "Year", "Month", "SKU_ID", "Region", "Product_Family", "Business_Unit", "SKU_Description",
               "Customer_Name", "Sales_Channel", "Units_Sold", "Units_Demand", "Revenue_USD", "Unit_Price_USD",
               "List_Price_USD", "Units_Status", "Demand_Status", "Source", "Value_Class", "n_source_rows"] + FLAG_COLS + ["Is_COVID"]
    global grid_position
    grid_position = position[added].value_counts()
    return grid[columns]


clean_monthly = build_monthly_grid(clean_keys, sku_master_clean, price_reference)
print(f"Grid rows: {len(clean_monthly):,} | series: {clean_monthly.groupby(['SKU_ID', 'Region']).ngroups:,}")
print(clean_monthly["Units_Status"].value_counts().to_string())
print("\nUnits_Status (rows) vs Demand_Status (columns):")
display(pd.crosstab(clean_monthly["Units_Status"], clean_monthly["Demand_Status"]))
unknown = clean_monthly[clean_monthly["Units_Status"] == "unknown_units"]
print("unknown_units cells by flag: ERP migration", int(unknown["Is_ERP_Migration"].sum()),
      "| Likely_Zero_Order", int(unknown["Likely_Zero_Order"].sum()),
      "| other", int((~unknown["Is_ERP_Migration"] & ~unknown["Likely_Zero_Order"]).sum()))
lzo_series = clean_monthly.loc[clean_monthly["Likely_Zero_Order"], ["SKU_ID", "Region"]].drop_duplicates()
known_cells = clean_monthly[clean_monthly["Units_Sold"].notna()]
lzo_known = known_cells.merge(lzo_series, on=["SKU_ID", "Region"])
print(f"Zero-order share of known months: series with Likely_Zero_Order cells {(lzo_known['Units_Sold'] == 0).mean():.1%}"
      f" ({len(lzo_series):,} series) vs all series {(known_cells['Units_Sold'] == 0).mean():.1%}")
print("\nAdded rows by position:")
print(grid_position.to_string())
inside = clean_monthly["Units_Status"].eq("missing_row")
print("Series with at least one added month:", clean_monthly[inside].groupby(["SKU_ID", "Region"]).ngroups)
''')

code("grid_assert", """
Check the final table: keys are unique, only the 6 test regions and sku_master SKUs appear, the date range is 2019-01 to 2026-10, unknown and missing units are missing (never 0), `Demand_Status` agrees with `Units_Demand`, and every test series that has history is present. The only test series missing from the clean table should be the 10 cold-start series of the 3 planned launches.
""", r'''
cm = clean_monthly
assert not cm.duplicated(KEY).any()
assert set(cm["Region"]) == set(TEST_REGIONS)
assert cm["SKU_ID"].isin(MASTER_SKUS).all()
assert cm["Date"].min() == FIRST_MONTH and cm["Date"].max() == LAST_MONTH
assert cm.loc[cm["Units_Status"].isin(["unknown_units", "missing_row"]), "Units_Sold"].isna().all()
assert cm.loc[cm["Units_Status"] == "missing_row", "Units_Demand"].isna().all()
assert (cm["Demand_Status"].eq("missing_row") == cm["Units_Status"].eq("missing_row")).all()
assert cm.loc[cm["Demand_Status"].isin(["unknown_units", "missing_row"]), "Units_Demand"].isna().all()
assert (cm.loc[cm["Demand_Status"] == "zero_order", "Units_Demand"] == 0).all()
assert (cm["Units_Demand"].dropna() >= 0).all()
assert len(cm[cm["Source"] != "grid"]) == len(clean_keys)

test_series = test[["SKU_ID", "Region"]].drop_duplicates()
clean_series = cm[["SKU_ID", "Region"]].drop_duplicates()
no_history = test_series.merge(clean_series, how="left", indicator=True).query("_merge == 'left_only'")
print("Test series without history:", len(no_history), sorted(no_history["SKU_ID"].unique()))
assert set(no_history["SKU_ID"]) == {"PMP-020", "PTC-029", "THM-012"} and len(no_history) == 10
print(f"Final table checks passed: {len(cm):,} rows")
''')

# ---------------------------------------------------------------------------
code("macro", """
Clean the macro indicators (issues #31 to #34). The duplicate 2022-06 rows differ only in PMI (53.9 vs 52.7) and the new-vehicle orders index (102.9 vs 104.3). Neither row is clearly the correction, so the two are averaged, which keeps the month and stays between both readings. PMI 4.79 in 2023-05 is a decimal shift and becomes 47.9 (the series runs between about 41 and 64). `Auto_Production_YoY_Pct` is a fraction in 2019 (for example -0.015) and a percent from 2020, so 2019 is multiplied by 100. Finally the 5 single missing cells are filled by linear interpolation in time between the neighbouring months. The order matters: fix the values first so the interpolation uses correct neighbours.
""", r'''
def clean_macro(mac):
    step = "11 macro"
    reset_step(step)
    out = mac.copy()
    out["Date"] = pd.to_datetime(out["Date"].str.strip(), format="%Y-%m")
    indicators = [c for c in out.columns if c not in ["Date", "Year", "Month"]]
    out[indicators] = out[indicators].astype(float)

    dup = out[out["Date"].duplicated(keep=False)]
    print("Duplicated month rows:")
    display(dup)
    averaged = out.groupby("Date", as_index=False)[indicators].mean()
    for d in dup["Date"].unique():
        for col in indicators:
            values = dup.loc[dup["Date"] == d, col]
            if values.nunique() > 1:
                log_changes(pd.DataFrame({"Date": [d]}), step, 31, col, " | ".join(values.astype(str)),
                            averaged.loc[averaged["Date"] == d, col].round(2).iloc[0], "Duplicate month rows averaged")
    out = averaged.round(4)

    pmi_bad = out["ISM_Manufacturing_PMI"] < 20
    log_changes(out[pmi_bad], step, 32, "ISM_Manufacturing_PMI", out.loc[pmi_bad, "ISM_Manufacturing_PMI"],
                out.loc[pmi_bad, "ISM_Manufacturing_PMI"] * 10, "Multiplied by 10 (decimal shift)")
    out.loc[pmi_bad, "ISM_Manufacturing_PMI"] *= 10

    y2019 = out["Date"].dt.year == 2019
    log_changes(out[y2019], step, 33, "Auto_Production_YoY_Pct", out.loc[y2019, "Auto_Production_YoY_Pct"],
                out.loc[y2019, "Auto_Production_YoY_Pct"] * 100, "Multiplied by 100 (fraction to percent)")
    out.loc[y2019, "Auto_Production_YoY_Pct"] = (out.loc[y2019, "Auto_Production_YoY_Pct"] * 100).round(2)

    missing = out[indicators].isna()
    filled = out.set_index("Date")[indicators].interpolate(method="time").round(2).reset_index(drop=True)
    for col in indicators:
        m = missing[col]
        log_changes(out[m], step, 34, col, np.nan, filled.loc[m, col], "Linear interpolation in time")
    out[indicators] = filled
    out.insert(1, "Year", out["Date"].dt.year)
    out.insert(2, "Month", out["Date"].dt.month)
    return out


macro_clean = clean_macro(raw["macro"])
display(register_counts("11 macro"))
''', heading="## 11. Macro indicators (issues #31 to #34)")

code("macro_assert", """
Check the cleaned macro table: 113 unique months from 2019-01 to 2028-05 with no gaps, no missing values, PMI between 35 and 70, and 2019 auto production now on the same scale as later years.
""", r'''
assert len(macro_clean) == 113 and macro_clean["Date"].is_unique
assert macro_clean["Date"].min() == pd.Timestamp("2019-01-01") and macro_clean["Date"].max() == pd.Timestamp("2028-05-01")
assert (macro_clean["Date"].diff().dropna().dt.days.between(28, 31)).all()
assert macro_clean.notna().all().all()
assert macro_clean["ISM_Manufacturing_PMI"].between(35, 70).all()
print(macro_clean.groupby("Year")["Auto_Production_YoY_Pct"].apply(lambda v: v.abs().mean()).round(2).to_dict())
display(macro_clean.describe().T[["min", "50%", "max"]])
''')

# ---------------------------------------------------------------------------
code("events", """
Clean the events calendar (issue #35). Dates are either `YYYY-MM` (month precision) or `YYYY-MM-DD` (day precision). A month-precision start becomes the first day of that month and a month-precision end the last day, so "2020-04 to 2020-06" covers the three months fully. The open-ended `EV-052` (Helios Auto Parts second Indian line, a permanent change) gets the end of the forecast window, 2028-05-31, and an `Is_Open_Ended` flag. Customer scopes are written as `Customer | Region`; they are split into `Scope_Customer` and `Scope_Region` (for region scopes, `Scope_Region` is the region itself), which makes joins with the sales table simple.
""", r'''
def parse_event_date(series, is_end):
    s = series.str.strip()
    month_only = s.str.fullmatch(r"\d{4}-\d{2}").eq(True)
    dates = pd.to_datetime(s.where(~month_only, s + "-01"), format="%Y-%m-%d")
    if is_end:
        dates = dates.where(~month_only, dates + pd.offsets.MonthEnd(0))
    return dates, month_only


def clean_events(ev):
    step = "12 events"
    reset_step(step)
    out = ev.copy()
    out["Start_Date"], start_month = parse_event_date(ev["Start_Date"], is_end=False)
    out["End_Date"], end_month = parse_event_date(ev["End_Date"], is_end=True)
    out["Date_Precision"] = np.where(start_month, "month", "day")

    day_start = ~start_month
    log_changes(out[day_start].assign(Record_ID=out["Event_ID"]), step, 35, "Start_Date", ev.loc[day_start, "Start_Date"],
                out.loc[day_start, "Start_Date"], "Day-precision date kept; expanded to month shares")
    open_ended = out["End_Date"].isna()
    out["Is_Open_Ended"] = open_ended
    out.loc[open_ended, "End_Date"] = pd.Timestamp("2028-05-31")
    log_changes(out[open_ended].assign(Record_ID=out["Event_ID"]), step, 35, "End_Date", np.nan, pd.Timestamp("2028-05-31"),
                "Open-ended event set to the end of the forecast window")

    parts = out["Scope_Value"].str.split(r"\s*\|\s*", expand=True, regex=True)
    is_customer = out["Scope_Type"] == "Customer"
    out["Scope_Customer"] = parts[0].where(is_customer)
    out["Scope_Region"] = parts[1].where(is_customer, out["Scope_Value"].where(out["Scope_Type"] == "Region"))
    return out


def expand_events(events_clean):
    """One row per event and month, with the share of the month the event is active."""
    spans = events_clean.assign(Start=events_clean["Start_Date"].dt.to_period("M").dt.to_timestamp(),
                                End=events_clean["End_Date"].dt.to_period("M").dt.to_timestamp())
    monthly = expand_months(spans[["Event_ID", "Start_Date", "End_Date", "Start", "End"]])
    month_end = monthly["Date"] + pd.offsets.MonthEnd(0)
    first = monthly[["Start_Date"]].assign(m=monthly["Date"]).max(axis=1)
    last = pd.concat([monthly["End_Date"], month_end], axis=1).min(axis=1)
    monthly["Days_Active"] = (last - first).dt.days + 1
    monthly["Share_Of_Month_Active"] = (monthly["Days_Active"] / monthly["Date"].dt.days_in_month).round(4)
    cols = ["Event_ID", "Scope_Type", "Scope_Value", "Scope_Customer", "Scope_Region", "Event_Type"]
    return monthly.drop(columns=["Start_Date", "End_Date"]).merge(events_clean[cols], on="Event_ID")


events_clean = clean_events(raw["events"])
events_monthly = expand_events(events_clean)
display(register_counts("12 events"))
display(events_clean[events_clean["Scope_Type"] == "Customer"][["Event_ID", "Start_Date", "End_Date", "Scope_Customer", "Scope_Region", "Is_Open_Ended"]])
display(events_monthly[events_monthly["Share_Of_Month_Active"] < 1].head(6))
print(f"Event months: {len(events_monthly):,} rows for {events_monthly['Event_ID'].nunique()} events")
''', heading="## 12. Events calendar (issue #35)")

code("events_assert", """
Check the events: every event has at least one month row, every share is above 0 and at most 1, no event ends before it starts, and month-precision events always cover full months.
""", r'''
assert events_monthly["Event_ID"].nunique() == len(events_clean) == 68
assert (events_monthly["Share_Of_Month_Active"] > 0).all() and (events_monthly["Share_Of_Month_Active"] <= 1).all()
assert (events_clean["Start_Date"] <= events_clean["End_Date"]).all()
month_events = events_clean.loc[events_clean["Date_Precision"] == "month", "Event_ID"]
month_shares = events_monthly.loc[events_monthly["Event_ID"].isin(month_events), "Share_Of_Month_Active"]
print("Month-precision event months with a share below 1:", (month_shares < 1).sum())
assert events_clean.loc[events_clean["Scope_Type"] == "Customer", ["Scope_Customer", "Scope_Region"]].notna().all().all()
print("Event checks passed")
''')

# ---------------------------------------------------------------------------
code("export", """
Write the cleaned tables and the anomaly register to `data/processed/`, and a per-issue summary to `reports/cleaning/cleaning_summary.csv`. The summary has one row per issue: the audit count (`Rows_Before`), the number of register rows for the issue (`Rows_Changed_Or_Flagged`; a fix that touches two columns of one record logs two rows) and the most common actions. The parquet files are read back to confirm they load with the right row counts.
""", r'''
anomaly_register = register_frame()

top_actions = (anomaly_register.groupby(["Issue_ID", "Action"]).size().rename("n").reset_index()
               .sort_values(["Issue_ID", "n"], ascending=[True, False])
               .groupby("Issue_ID").head(3)
               .groupby("Issue_ID")["Action"].agg("; ".join))
cleaning_summary = ISSUES.reset_index().assign(
    Rows_Changed_Or_Flagged=lambda d: d["Issue_ID"].map(anomaly_register.groupby("Issue_ID").size()).fillna(0).astype(int),
    Action=lambda d: d["Issue_ID"].map(top_actions).fillna(""),
)[["Issue_ID", "Issue", "File", "Category", "Rows_Before", "Rows_Changed_Or_Flagged", "Action"]]

outputs = {
    "clean_monthly.parquet": clean_monthly,
    "sku_master_clean.parquet": sku_master_clean,
    "stockouts_clean.parquet": stockouts_clean,
    "macro_clean.parquet": macro_clean,
    "events_clean.parquet": events_clean,
    "events_monthly.parquet": events_monthly,
}
for filename, table in outputs.items():
    path = os.path.join(OUT_DATA, filename)
    table.to_parquet(path, index=False)
    back = pd.read_parquet(path)
    assert back.shape == table.shape, filename
    print(f"{filename}: {len(back):,} rows x {back.shape[1]} columns (read back OK)")

anomaly_register.to_csv(os.path.join(OUT_DATA, "anomaly_register.csv"), index=False, lineterminator="\n")
cleaning_summary.to_csv(os.path.join(OUT_REPORTS, "cleaning_summary.csv"), index=False, lineterminator="\n")
print(f"anomaly_register.csv: {len(anomaly_register):,} rows")
print(f"cleaning_summary.csv: {len(cleaning_summary)} issues")
assert set(range(1, 36)) <= set(anomaly_register["Issue_ID"])
display(cleaning_summary)
''', heading="## 13. Export")

# ---------------------------------------------------------------------------
code("before_after", """
Compare monthly totals before and after cleaning. "Raw" is the naive reading a newcomer would make: latest load per Record_ID, commas removed, units summed as they are (with the x10 and x100 errors and with negatives). "Clean" is `Units_Sold` and `Units_Demand` from the final table. The gap between the clean lines shows where supply limits held sales below demand, mostly in the chip shortage (2021 to 2022).
""", r'''
naive = train_raw.copy()
naive_parts = parse_year_month(naive["Date"])
naive["Date"] = pd.to_datetime(pd.DataFrame({"year": naive_parts["year"].replace(2062, 2026), "month": naive_parts["month"], "day": 1}))
naive["Load_Timestamp"] = pd.to_datetime(naive["Load_Timestamp"])
naive = naive.sort_values("Load_Timestamp", kind="stable").drop_duplicates("Record_ID", keep="last")
naive_units = parse_number(naive["Units_Sold"]).groupby(naive["Date"]).sum()

monthly_totals = pd.DataFrame({
    "Raw (dedup only)": naive_units,
    "Clean Units_Sold": clean_monthly.groupby("Date")["Units_Sold"].sum(),
    "Clean Units_Demand": clean_monthly.groupby("Date")["Units_Demand"].sum(),
})
ax = monthly_totals.plot(figsize=(13, 5))
ax.set_title("Monthly total units: raw vs clean")
ax.set_ylabel("Units")
plt.show()

yearly = monthly_totals.groupby(monthly_totals.index.year).sum().round(0).astype(int)
yearly["Demand minus sold"] = yearly["Clean Units_Demand"] - yearly["Clean Units_Sold"]
display(yearly)
''', heading="## 14. Before and after")

code("latam_erp", """
Look at Latin America in 2022 to 2024. In 2023-03 to 2023-05 the ERP migration (EV-033) left about 130 rows a month with unknown units. Summing units with missing values read as 0 shows a false dip. A fair comparison is the average units per row with known units, times the number of rows, which assumes the unknown rows sell like the others. The flag `Is_ERP_Migration` lets the modelling notebook mask these cells instead.
""", r'''
la = clean_monthly[(clean_monthly["Region"] == "Latin America") & clean_monthly["Date"].between("2022-07-01", "2023-12-01")
                   & (clean_monthly["Source"] != "grid")]
la_month = la.groupby("Date").agg(rows=("Units_Sold", "size"), known=("Units_Sold", "count"),
                                  units=("Units_Sold", "sum"), erp=("Is_ERP_Migration", "sum"))
la_month["Missing read as 0"] = la_month["units"]
la_month["Scaled to all rows"] = la_month["units"] / la_month["known"] * la_month["rows"]
ax = la_month[["Missing read as 0", "Scaled to all rows"]].plot(figsize=(12, 4), marker="o")
ax.axvspan(pd.Timestamp("2023-03-01"), pd.Timestamp("2023-05-01"), color="orange", alpha=0.2, label="EV-033")
ax.set_title("Latin America monthly units around the ERP migration")
ax.legend()
plt.show()
display(la_month.loc["2023-01-01":"2023-07-01"].round(0))
''')

code("register_overview", """
Summarise the anomaly register by category and by issue, and plot the number of register rows per issue, coloured by the issue's main category (one issue can hold rows of more than one category, for example #12 has rebuilt values, unknown values and the ERP flag). This is the "data health" view the dashboard needs.
""", r'''
display(anomaly_register.groupby(["Category"]).size().rename("Register_Rows").to_frame())
per_issue = anomaly_register.groupby("Issue_ID").size().rename("Rows").reset_index()
per_issue["Category"] = per_issue["Issue_ID"].map(ISSUES["Category"])
fig, ax = plt.subplots(figsize=(13, 5))
colors = per_issue["Category"].map({"Data error": "tab:red", "Real event": "tab:green",
                                    "Master data error": "tab:purple", "Unknown": "tab:gray"})
ax.bar(per_issue["Issue_ID"].astype(str), per_issue["Rows"], color=colors)
ax.set_yscale("log")
ax.set_xlabel("Issue_ID (problem.md section 6)")
ax.set_ylabel("Register rows (log scale)")
ax.set_title("Anomaly register rows per issue (red: data error, green: real event, purple: master data, grey: unknown)")
plt.show()
print("Units_Status share of the final grid (%):")
print((clean_monthly["Units_Status"].value_counts(normalize=True) * 100).round(2).to_string())
''')

md(RESULTS.get("summary", "## 15. Summary of cleaning\n\nPending."))


# ---------------------------------------------------------------------------
def build():
    nb = nbformat.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "venv", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    cells = []
    for kind, payload in CELLS:
        if kind == "md":
            cells.append(nbformat.v4.new_markdown_cell(payload))
            continue
        cell_id, purpose, source, heading = payload
        parts = []
        if heading:
            parts.append(heading)
        parts.append(f"**Purpose:** {purpose}")
        parts.append(f"**Result:** {RESULTS.get(cell_id, 'Pending.').strip()}")
        cells.append(nbformat.v4.new_markdown_cell("\n\n".join(parts)))
        cells.append(nbformat.v4.new_code_cell(source))
    nb.cells = cells
    nbformat.write(nb, NB_PATH)
    print(f"wrote {NB_PATH} with {len(cells)} cells")


if __name__ == "__main__":
    build()
