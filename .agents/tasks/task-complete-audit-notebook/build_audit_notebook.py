"""Build notebooks/audit.ipynb from cell definitions.

Each code cell is preceded by a markdown cell with **Purpose:** and **Result:**.
Result text lives in results.py (RESULTS dict keyed by cell id) so it can be
filled in after a first execution.

Run from workspace root:
.venv/bin/python .agents/tasks/task-complete-audit-notebook/build_audit_notebook.py
"""
import importlib.util
import os

import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
NB_PATH = os.path.join(ROOT, "notebooks", "audit.ipynb")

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
# Data quality audit

**Goal:** check every input file for data problems before any cleaning or modelling. This notebook is an **audit only**. It finds and counts problems and saves the findings as tables. It does not change or save any cleaned data. Cleaning happens in a later notebook, which can use the counts here as a checklist.

**Inputs:** the raw CSV files in `student_data/` (train, test, sample_submission, sku_master, macro_indicators, inventory_stockouts, events_calendar).

**Outputs:** audit tables written as CSV files to `reports/audit/`.

**How to read it:** each code cell has a short note above it. **Purpose** says what the cell does and why. **Result** says what the output showed when the notebook was last run.
""")

code("imports", """
Load the libraries used in the notebook and set display options so wide tables are shown in full. The input and output folders are defined once here.
""", r'''
import os
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 100)
pd.set_option("display.max_colwidth", 80)
pd.set_option("display.width", 200)

DATA_PATH = "../student_data/"
OUTPUT_PATH = "../reports/audit/"
''', heading="## 1. Load the data")

code("load", """
Read every CSV file as text (`dtype=str`) so pandas does not guess types and hide problems such as `9,600` or `-` in a number column. `keep_default_na=False` stops pandas from turning words like `NA` (a region alias) into missing values. Then cells that are empty or only spaces become real missing values (`NaN`). A raw copy of each file is kept in `raw` so we can still count values with extra spaces later.
""", r'''
files = {
    "train": "train.csv",
    "test": "test.csv",
    "sample_submission": "sample_submission.csv",
    "sku": "sku_master.csv",
    "macro": "macro_indicators.csv",
    "stockouts": "inventory_stockouts.csv",
    "events": "events_calendar.csv",
}

raw = {}
data = {}

for name, filename in files.items():
    df_raw = pd.read_csv(
        os.path.join(DATA_PATH, filename),
        dtype=str,
        keep_default_na=False,
    )
    raw[name] = df_raw

    # Empty or whitespace-only strings become NaN; replace() returns a new frame
    data[name] = df_raw.replace(r"^\s*$", np.nan, regex=True)

    print(f"{name}: {df_raw.shape[0]:,} rows, {df_raw.shape[1]} columns")
''')

code("aliases", """
Give each dataset a short variable name so later cells are easier to read.
""", r'''
train = data["train"]
test = data["test"]
sample_submission = data["sample_submission"]
sku = data["sku"]
macro = data["macro"]
stockouts = data["stockouts"]
events = data["events"]
''')

# ---------------------------------------------------------------------------
code("overview", """
Build a one-row-per-file overview: size, fully duplicated rows, missing cells and memory use. This shows where to look first.
""", r'''
dataset_overview = pd.DataFrame([
    {
        "Dataset": name,
        "Rows": df.shape[0],
        "Columns": df.shape[1],
        "Total_Cells": df.size,
        "Duplicate_Rows": df.duplicated().sum(),
        "Missing_Cells": df.isna().sum().sum(),
        "Memory_MB": round(df.memory_usage(deep=True).sum() / (1024 ** 2), 2),
    }
    for name, df in data.items()
])

display(dataset_overview)
''', heading="## 2. Overview and column profiling")

code("profile", """
Profile every column of every file: number of distinct values, missing values, and how many values have leading or trailing spaces. The space count uses the raw text (before the blank-to-NaN step), because a value like `" BSS-001"` looks the same as `"BSS-001"` on screen but will not match in a join.
""", r'''
def profile_dataset(df, df_raw, dataset_name):
    results = []
    for col in df.columns:
        series = df[col]
        raw_text = df_raw[col]
        stripped = raw_text.str.strip()
        results.append({
            "Dataset": dataset_name,
            "Column": col,
            "Total_Rows": len(series),
            "Unique_Count": series.nunique(dropna=True),
            "Null_Count": series.isna().sum(),
            "Missing_Percentage": round(series.isna().mean() * 100, 2),
            "Leading_Trailing_Space_Count": ((raw_text != stripped) & (stripped != "")).sum(),
        })
    return pd.DataFrame(results)


complete_profile = pd.concat(
    [profile_dataset(df, raw[name], name) for name, df in data.items()],
    ignore_index=True,
)

display(complete_profile)
''')

# ---------------------------------------------------------------------------
code("missing", """
List the missing values per column, sorted from most to least missing. Only columns with at least one missing value are shown; the full table is exported.
""", r'''
missing_report = pd.DataFrame([
    {
        "Dataset": name,
        "Column": col,
        "Null_Count": df[col].isna().sum(),
        "Missing_Percentage": round(df[col].isna().mean() * 100, 2),
    }
    for name, df in data.items()
    for col in df.columns
]).sort_values("Null_Count", ascending=False)

display(missing_report[missing_report["Null_Count"] > 0])
''', heading="## 3. Missing values")

code("missing_heatmap", """
Draw a heatmap of missing values for each file that has any. Each light line is a missing cell, so we can see whether gaps are spread out or clustered in certain rows.
""", r'''
for name, df in data.items():
    if not df.isna().any().any():
        print(f"{name}: no missing values, heatmap skipped")
        continue

    plt.figure(figsize=(14, 4))
    sns.heatmap(df.isna(), cbar=False, yticklabels=False)
    plt.title(f"Missing values - {name}")
    plt.xlabel("Columns")
    plt.tight_layout()
    plt.show()
''')

# ---------------------------------------------------------------------------
code("date_columns", """
Find the date columns in each file by name (columns containing `date`, `time` or `timestamp`).
""", r'''
date_columns = {
    name: [
        col for col in df.columns
        if any(keyword in col.lower() for keyword in ["date", "time", "timestamp"])
    ]
    for name, df in data.items()
}

for name, cols in date_columns.items():
    print(f"{name}: {cols}")
''', heading="## 4. Date formats")

code("date_formats", """
Find which date formats are used. Each value is turned into a "shape": every digit becomes `9` and every letter becomes `a`. So `2024-03` becomes `9999-99` and `Mar 2024` becomes `aaa 9999`. Counting shapes shows every format in a column without having to guess the formats first. Each shape gets a readable label and one example value.
""", r'''
SHAPE_LABELS = {
    "9999-99": "YYYY-MM",
    "9999/99": "YYYY/MM",
    "9999-99-99": "YYYY-MM-DD",
    "99/9999": "MM/YYYY",
    "99-9999": "MM-YYYY",
    "aaa 9999": "Mon YYYY",
    "aaa-9999": "Mon-YYYY",
    "9999-99-99 99:99:99": "YYYY-MM-DD HH:MM:SS (timestamp)",
    "<missing>": "Missing",
}


def date_shape(series):
    return (
        series.str.replace(r"\d", "9", regex=True)
        .str.replace(r"[A-Za-z]", "a", regex=True)
        .fillna("<missing>")
    )


date_rows = []
for name, cols in date_columns.items():
    for col in cols:
        values = data[name][col]
        shape = date_shape(values)
        examples = values.groupby(shape).first()
        for shp, count in shape.value_counts().items():
            date_rows.append({
                "Dataset": name,
                "Column": col,
                "Shape": shp,
                "Format_Label": SHAPE_LABELS.get(shp, "Other"),
                "Count": count,
                "Example": examples.get(shp),
            })

date_audit = pd.DataFrame(date_rows)
display(date_audit)

train_date_formats = date_audit[(date_audit["Dataset"] == "train") & (date_audit["Column"] == "Date")]
non_standard_dates = train_date_formats.loc[train_date_formats["Format_Label"] != "YYYY-MM", "Count"].sum()
print(f"train Date values not in YYYY-MM: {non_standard_dates:,}")
''')

# ---------------------------------------------------------------------------
code("date_parse", """
Write a small helper that reads every date shape found above and returns the year and month as numbers. This is for checking only; the data itself is not changed. Then apply it to the train `Date` column and confirm every value could be read.
""", r'''
MONTH_NUMBERS = {
    m: i for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
}


def parse_year_month(series):
    """Return a DataFrame with numeric year and month for any of the date shapes (audit only)."""
    s = series.str.strip()
    year_first = s.str.extract(r"^(\d{4})[-/](\d{1,2})(?:-\d{1,2})?(?:\s.*)?$")
    month_first = s.str.extract(r"^(\d{1,2})[-/](\d{4})$")
    month_name = s.str.extract(r"^([A-Za-z]{3})[ -](\d{4})$")

    year = year_first[0].fillna(month_first[1]).fillna(month_name[1])
    month = year_first[1].fillna(month_first[0]).astype(float)
    month = month.fillna(month_name[0].str.lower().map(MONTH_NUMBERS))
    return pd.DataFrame({"year": pd.to_numeric(year), "month": month}, index=series.index)


train_dates = parse_year_month(train["Date"])
print("train Date values that could not be parsed:", train_dates.isna().any(axis=1).sum())
print("\nParsed year counts:")
print(train_dates["year"].value_counts().sort_index())
''', heading="## 5. Date consistency")

code("date_vs_load", """
Compare each sale's `Date` with its `Load_Timestamp` (when the row was loaded into the warehouse). The lag is measured in months. A row cannot be loaded before the month it describes, so a negative lag points to a wrong date.
""", r'''
load_ts = pd.to_datetime(train["Load_Timestamp"], format="%Y-%m-%d %H:%M:%S")
load_lag_months = (
    (load_ts.dt.year * 12 + load_ts.dt.month)
    - (train_dates["year"] * 12 + train_dates["month"])
)

print("Load lag in months (load month minus Date month):")
print(load_lag_months.value_counts().sort_index())

future_dates = train_dates["year"] > load_ts.dt.year
print(f"\nRows whose Date year is after the load year: {future_dates.sum()}")
print("Their Date years:", train_dates.loc[future_dates, "year"].value_counts().to_dict())
display(train.loc[future_dates, ["Record_ID", "Date", "Year", "Month", "Load_Timestamp"]].head(5))
''')

code("date_vs_year_month", """
Check whether the separate `Year` and `Month` columns agree with the `Date` column. If they disagree, we need to know which one to trust.
""", r'''
year_col = pd.to_numeric(train["Year"])
month_col = pd.to_numeric(train["Month"])

year_mismatch = year_col != train_dates["year"]
month_mismatch = month_col != train_dates["month"]

print(f"Year column differs from Date year: {year_mismatch.sum()}")
print("  of which the Date year is 2062:", (year_mismatch & (train_dates["year"] == 2062)).sum())
print(f"Month column differs from Date month: {month_mismatch.sum()}")
print("Month column minus Date month (mod 12):",
      ((month_col - train_dates["month"]) % 12)[month_mismatch].value_counts().to_dict())

display(train.loc[month_mismatch, ["Record_ID", "Date", "Year", "Month", "Load_Timestamp"]].head(5))

# Month key with the 2062 typo read as 2026, used for grouping later (audit only)
audit_year = train_dates["year"].where(train_dates["year"] != 2062, 2026)
train_month_key = (audit_year * 100 + train_dates["month"]).astype(int)
''')

# ---------------------------------------------------------------------------
code("labels_summary", """
Check the label columns `Region`, `Sales_Channel`, `Customer_Name` and `SKU_ID` in train. `test.csv` uses clean labels, so its values are the reference set (for SKU_ID the reference is `sku_master`). For each column we count the distinct raw values and the rows whose value is not in the clean set.
""", r'''
clean_sets = {
    "Region": set(test["Region"].dropna()),
    "Sales_Channel": set(test["Sales_Channel"].dropna()),
    "Customer_Name": set(test["Customer_Name"].dropna()),
    "SKU_ID": set(sku["SKU_ID"].dropna()),
}

label_rows = []
for col, clean in clean_sets.items():
    values = train[col]
    not_clean = values.notna() & ~values.isin(clean)
    label_rows.append({
        "Column": col,
        "Raw_Distinct_Values": values.nunique(dropna=True),
        "Clean_Distinct_Values": len(clean),
        "Null_Rows": values.isna().sum(),
        "Rows_Not_In_Clean_Set": not_clean.sum(),
        "Distinct_Values_Not_In_Clean_Set": values[not_clean].nunique(),
    })

label_variant_audit = pd.DataFrame(label_rows)
display(label_variant_audit)
''', heading="## 6. Label variants")

code("labels_values", """
Show the actual variant spellings for `Region`, `Sales_Channel` and `Customer_Name` (values not in the clean set), with their row counts. This tells the cleaning notebook what mapping it needs.
""", r'''
for col in ["Region", "Sales_Channel", "Customer_Name"]:
    values = train[col]
    variants = values[values.notna() & ~values.isin(clean_sets[col])]
    print(f"\n{col}: clean values = {sorted(clean_sets[col])}")
    print(f"Variant values ({variants.nunique()} distinct, {len(variants):,} rows), top 25:")
    print(variants.value_counts().head(25).to_string())
''')

code("region_map", """
Map region spellings to the 6 clean regions with a small lookup table (lower case, spaces trimmed). The mapping is used only to group rows by region in later checks. We confirm that every non-missing region is covered.
""", r'''
REGION_MAP = {
    "india": "India",
    "asia pacific": "Asia Pacific", "apac": "Asia Pacific", "asia-pacific": "Asia Pacific",
    "europe": "Europe", "eu": "Europe",
    "latin america": "Latin America", "latam": "Latin America", "latin-america": "Latin America",
    "north america": "North America", "n. america": "North America", "na": "North America",
    "middle east & africa": "Middle East & Africa", "middle east and africa": "Middle East & Africa",
    "me&a": "Middle East & Africa", "mea": "Middle East & Africa",
}

train_region = train["Region"].str.strip().str.lower().map(REGION_MAP)
unmapped_region = train["Region"].notna() & train_region.isna()
print("Non-missing regions not covered by the map:", unmapped_region.sum())
print("Rows per mapped region (raw rows):")
print(train_region.value_counts(dropna=False).to_string())
''')

code("sku_variants", """
Classify the SKU_ID variants. A simple canonical form (upper case, trimmed, three letters, a hyphen, three digits) is built for counting only. Then each raw value that differs from its canonical form is tagged with the kind of problem. One value can have more than one problem, so the type counts can add up to more than the total.
""", r'''
sku_stripped = train["SKU_ID"].str.strip()
sku_parts = sku_stripped.str.upper().str.extract(r"^([A-Z]{3})[-_]?(\d{1,3})$")
train_sku = (sku_parts[0] + "-" + sku_parts[1].str.zfill(3)).fillna(sku_stripped)

sku_is_variant = train["SKU_ID"] != train_sku
variant_values = train.loc[sku_is_variant, "SKU_ID"]
variant_stripped = variant_values.str.strip()

sku_variant_types = pd.Series({
    "Leading or trailing space": (variant_values != variant_stripped).sum(),
    "Lower case letters": (variant_stripped != variant_stripped.str.upper()).sum(),
    "Underscore instead of hyphen": variant_stripped.str.contains("_").sum(),
    "Missing hyphen": variant_stripped.str.fullmatch(r"[A-Za-z]{3}\d+").sum(),
    "Dropped leading zeros": variant_stripped.str.fullmatch(r"[A-Za-z]{3}[-_]?\d{1,2}").sum(),
}, name="Rows")

print(f"Raw distinct SKU_ID values: {train['SKU_ID'].nunique():,}")
print(f"Distinct canonical SKUs: {train_sku.nunique()}")
print(f"Rows whose raw SKU_ID is not canonical: {sku_is_variant.sum():,}")
print("Canonical SKUs not in sku_master:", sorted(set(train_sku) - set(sku["SKU_ID"])))
display(sku_variant_types.to_frame())
display(pd.DataFrame({"Raw": variant_values, "Canonical": train_sku[sku_is_variant]}).drop_duplicates("Raw").head(10))

label_variant_audit = pd.concat([
    label_variant_audit,
    sku_variant_types.rename_axis("Column").reset_index()
    .assign(Column=lambda d: "SKU_ID variant: " + d["Column"])
    .rename(columns={"Rows": "Rows_Not_In_Clean_Set"}),
], ignore_index=True).convert_dtypes()
''')

# ---------------------------------------------------------------------------
code("id_repeats", """
For every ID-like column (name contains `id`), count distinct values and how many rows repeat an earlier value. In `train`, `Record_ID` should be unique; in `sku_master`, `SKU_ID` should be unique. In other files a repeated SKU_ID is normal (one row per month).
""", r'''
id_rows = []
for name, df in data.items():
    for col in [c for c in df.columns if "id" in c.lower()]:
        id_rows.append({
            "Dataset": name,
            "Column": col,
            "Check": "Repeated values (rows after the first)",
            "Unique_Values": df[col].nunique(dropna=True),
            "Count": df[col].duplicated().sum(),
        })

id_repeat_summary = pd.DataFrame(id_rows)
display(id_repeat_summary)
''', heading="## 7. Duplicates")

code("record_dups", """
Look inside the repeated `Record_ID` rows in train. Some repeats are exact copies (the same row loaded twice). Others share the ID but differ in some columns, which means a later load corrected or changed the row. For each Record_ID group we count how many distinct values each column has; more than 1 means the column differs inside the group. This is a fast, vectorised check.
""", r'''
dup_rows = train[train.duplicated("Record_ID", keep=False)]
extra_rows = train.duplicated("Record_ID").sum()
identical_extra_rows = train.duplicated().sum()

compare_cols = [c for c in train.columns if c != "Record_ID"]
distinct_per_group = dup_rows.groupby("Record_ID")[compare_cols].nunique(dropna=False)
column_differs = distinct_per_group > 1
differing_ids = column_differs.any(axis=1)

print(f"Rows in repeated Record_ID groups: {len(dup_rows):,}")
print(f"Repeated Record_IDs: {dup_rows['Record_ID'].nunique():,}")
print("Group sizes:", dup_rows.groupby("Record_ID").size().value_counts().to_dict())
print(f"Extra rows (beyond the first per Record_ID): {extra_rows:,}")
print(f"Extra rows that are exact copies of another row: {identical_extra_rows:,}")
print(f"Record_IDs whose rows differ in at least one column: {differing_ids.sum():,}")

duplicate_record_diff_audit = (
    column_differs.sum()
    .rename("Record_IDs_Where_Column_Differs")
    .rename_axis("Column")
    .reset_index()
    .sort_values("Record_IDs_Where_Column_Differs", ascending=False)
)
display(duplicate_record_diff_audit[duplicate_record_diff_audit["Record_IDs_Where_Column_Differs"] > 0])

print("Columns that differ together (top combinations):")
print(column_differs[differing_ids].apply(lambda r: " + ".join(r.index[r]), axis=1).value_counts().head(8).to_string())

example_ids = differing_ids[differing_ids].index[:3]
display(dup_rows[dup_rows["Record_ID"].isin(example_ids)].sort_values(["Record_ID", "Load_Timestamp"]))
''')

code("dedup_mask", """
Build a "latest load" flag: for each Record_ID keep only the row with the newest `Load_Timestamp`. This is the usual rule for double loads. The flag is used only to report counts on de-duplicated rows ("dedup") so they can be compared with the problem analysis. The data is not changed. We also build the duplicate summary table that is exported.
""", r'''
latest_index = (
    train.assign(_load_ts=load_ts)
    .sort_values("_load_ts", kind="stable")
    .drop_duplicates("Record_ID", keep="last")
    .index
)
is_latest = pd.Series(False, index=train.index)
is_latest.loc[latest_index] = True
print(f"Rows: {len(train):,} raw, {is_latest.sum():,} after keeping the latest load per Record_ID")

duplicate_report = pd.concat([
    id_repeat_summary,
    pd.DataFrame([
        {"Dataset": "train", "Column": "Record_ID", "Check": "Extra rows beyond the first", "Count": extra_rows},
        {"Dataset": "train", "Column": "Record_ID", "Check": "Extra rows that are exact copies", "Count": identical_extra_rows},
        {"Dataset": "train", "Column": "Record_ID", "Check": "Record_IDs with differing rows", "Count": differing_ids.sum()},
        {"Dataset": "train", "Column": "Record_ID", "Check": "Rows after keeping latest load", "Count": is_latest.sum()},
    ]),
], ignore_index=True)
duplicate_report["Unique_Values"] = duplicate_report["Unique_Values"].astype("Int64")
display(duplicate_report)
''')

# ---------------------------------------------------------------------------
code("numeric_failures", """
Find the values in the number columns that a plain `pd.to_numeric` cannot read. Each such value would silently become missing, so we list them by pattern with an example.
""", r'''
numeric_cols = ["Units_Sold", "Unit_Price_USD", "Revenue_USD"]
parse_rows = []

for col in numeric_cols:
    values = train[col]
    failed = values[values.notna() & pd.to_numeric(values, errors="coerce").isna()]
    pattern = np.select(
        [failed.str.strip() == "-", failed.str.contains(",")],
        ["dash '-'", "thousands separator ','"],
        default="other",
    )
    pattern = pd.Series(pattern, index=failed.index)
    for pat, count in pattern.value_counts().items():
        parse_rows.append({
            "Column": col,
            "Pattern": pat,
            "Count": count,
            "Example": failed[pattern == pat].iloc[0],
        })
    print(f"{col}: {len(failed)} non-missing values cannot be read as numbers")

numeric_parse_audit = pd.DataFrame(parse_rows, columns=["Column", "Pattern", "Count", "Example"])
display(numeric_parse_audit)
''', heading="## 8. Numeric parsing")

code("numeric_convert", """
Convert the three number columns for the checks that follow. Commas are removed so `9,600` reads as 9600, and `-` is treated as missing. This conversion is for the audit only. Then count missing, negative and zero values per column, on raw rows and on dedup rows.
""", r'''
def audit_number(series):
    return pd.to_numeric(
        series.str.replace(",", "", regex=False).str.strip().replace("-", np.nan),
        errors="coerce",
    )


units = audit_number(train["Units_Sold"])
price = audit_number(train["Unit_Price_USD"])
revenue = audit_number(train["Revenue_USD"])

numeric_summary = pd.DataFrame([
    {
        "Column": col,
        "Missing_Raw": s.isna().sum(),
        "Missing_Dedup": (s.isna() & is_latest).sum(),
        "Negative_Raw": (s < 0).sum(),
        "Negative_Dedup": ((s < 0) & is_latest).sum(),
        "Zero_Raw": (s == 0).sum(),
        "Zero_Dedup": ((s == 0) & is_latest).sum(),
    }
    for col, s in [("Units_Sold", units), ("Unit_Price_USD", price), ("Revenue_USD", revenue)]
])
display(numeric_summary)

print("Negative units that also have negative revenue:", ((units < 0) & (revenue < 0)).sum())
print("Units with a comma, values after removing it:",
      units[train["Units_Sold"].str.contains(",", na=False)].describe()[["min", "50%", "max"]].to_dict())

numeric_parse_audit = pd.concat([
    numeric_parse_audit,
    numeric_summary.melt(id_vars="Column", var_name="Pattern", value_name="Count"),
], ignore_index=True)
''')

# ---------------------------------------------------------------------------
code("revenue_ratio", """
Check that revenue equals units times price. We compute `ratio = Revenue / (Units x Price)`. A ratio of 1 is correct. The histogram in the next cell can only use rows with a positive ratio, so first we count the rows that drop out of that check and why. Negative-unit rows are counted separately: their revenue is also negative, so their ratio is positive and they stay in the check. Finally a crosstab of missing units against missing revenue shows which missing values can be rebuilt from the other two columns.
""", r'''
expected_revenue = units * price
ratio = (revenue / expected_revenue).replace([np.inf, -np.inf], np.nan)
log_ratio = np.log10(ratio.where(ratio > 0))

# Reasons a row gets no positive ratio (the reasons can overlap)
excluded_checks = {
    "Units missing": units.isna(),
    "Revenue missing": revenue.isna(),
    "Price missing": price.isna(),
    "Units 0 (ratio undefined)": units == 0,
    "Price 0 with units > 0": (price == 0) & (units > 0),
}

ratio_exclusions = pd.DataFrame([
    {"Reason": reason, "Raw_Rows": mask.sum(), "Dedup_Rows": (mask & is_latest).sum(),
     "Rows_Without_Ratio": (mask & log_ratio.isna()).sum()}
    for reason, mask in excluded_checks.items()
])
display(ratio_exclusions)
print("Rows with no positive ratio (any reason):", log_ratio.isna().sum(),
      "| dedup:", (log_ratio.isna() & is_latest).sum())

negative_units = units < 0
print("\nNegative units:", negative_units.sum(), "rows (dedup", (negative_units & is_latest).sum(), ")",
      "| revenue also negative:", (negative_units & (revenue < 0)).sum(),
      "| still have a positive ratio:", (negative_units & log_ratio.notna()).sum())

pz = (price == 0) & (units > 0)
print("Price 0 with units > 0: revenue is 0 on", (pz & (revenue == 0)).sum(), "of", pz.sum(), "rows")

print("\nMissing units vs missing revenue (dedup rows):")
display(pd.crosstab(units[is_latest].isna().rename("Units_Missing"),
                    revenue[is_latest].isna().rename("Revenue_Missing"), margins=True))
rebuildable_units = units.isna() & revenue.notna() & (price > 0)
print("Units missing but revenue and price (> 0) present, so units = revenue / price can be rebuilt:",
      rebuildable_units.sum(), "rows | dedup:", (rebuildable_units & is_latest).sum())
print("Units and revenue both missing (cannot be rebuilt):", (units.isna() & revenue.isna()).sum(),
      "rows | dedup:", (units.isna() & revenue.isna() & is_latest).sum())
units_missing_price0 = units.isna() & revenue.notna() & (price == 0)
print("Units missing, revenue present but price 0 (cannot be rebuilt):", units_missing_price0.sum(),
      "rows | dedup:", (units_missing_price0 & is_latest).sum(),
      "| revenue is 0 on", (units_missing_price0 & (revenue == 0)).sum(), "of them")
print("Rows with a usable positive ratio:", log_ratio.notna().sum())
''', heading="## 9. Revenue and price consistency")

code("revenue_hist", """
Plot the log10 of the ratio. A correct row sits at 0. A spike at +1 means revenue is 10 times too high, -1 means 10 times too low, and so on.
""", r'''
plt.figure(figsize=(12, 5))
sns.histplot(log_ratio.dropna(), bins=100)
plt.axvline(0, color="red", linestyle="--")
plt.yscale("log")
plt.title("Revenue scale check (log scale on the count axis)")
plt.xlabel("log10(Revenue / (Units Sold x Unit Price))")
plt.ylabel("Rows")
plt.show()
''')

code("revenue_buckets", """
Put each ratio into a bucket (about 1, 10, 100, 0.1, 0.01, or other) and count rows. Then build `revenue_audit` with only the flagged rows (ratio not about 1, or excluded for a reason above). The old export kept every row (about 10.8 MB). Only flagged rows are useful for cleaning, so the CSV is now much smaller.
""", r'''
def ratio_bucket(log_values):
    nearest = log_values.round()
    close = (log_values - nearest).abs() < 0.05
    labels = {-2: "~0.01", -1: "~0.1", 0: "~1", 1: "~10", 2: "~100"}
    bucket = nearest.map(labels).where(close, "other")
    return bucket.where(log_values.notna(), "not computable")


revenue_bucket = ratio_bucket(log_ratio)
revenue_buckets = pd.DataFrame({
    "Raw_Rows": revenue_bucket.value_counts(),
    "Dedup_Rows": revenue_bucket[is_latest].value_counts(),
}).fillna(0).astype(int)
display(revenue_buckets)

flag_reason = revenue_bucket.where(revenue_bucket != "~1", "")
# Exclusion reasons only replace "not computable"; the first matching reason wins
for reason, mask in excluded_checks.items():
    flag_reason = flag_reason.mask(mask & (flag_reason == "not computable"), reason)
# Negative units keep a positive ratio; flag them only when the ratio itself looks fine
flag_reason = flag_reason.mask(negative_units & (flag_reason == ""), "Negative units (ratio ~1)")

revenue_audit = pd.DataFrame({
    "Record_ID": train["Record_ID"],
    "Date": train["Date"],
    "SKU_Canonical": train_sku,
    "Region_Mapped": train_region,
    "Units_Sold": units,
    "Unit_Price_USD": price,
    "Expected_Revenue": expected_revenue,
    "Actual_Revenue": revenue,
    "Ratio": ratio,
    "Log_Ratio": log_ratio,
    "Ratio_Bucket": revenue_bucket,
    "Flag": flag_reason,
    "Is_Latest_Load": is_latest,
})
revenue_audit = revenue_audit[revenue_audit["Flag"] != ""]
print(f"Flagged rows kept in revenue_audit: {len(revenue_audit):,}")
display(revenue_audit["Flag"].value_counts().to_frame("Rows"))
''')

code("price_median", """
Check prices against a reference. For each canonical SKU and year, the median price over dedup rows with price above 0 is the "normal" price. In 2022 the reference leaves out 2022-07 to 2022-12, because the real 6% surcharge (EV-027) covers half that year and would otherwise pull the median up to the surcharged price, making January to June look 5.7% low. Each row's price is divided by the reference and bucketed. A ratio near 1 is normal, near 10 or 100 is a scale error, and 0.8 to 0.9 means 10 to 20 percent too cheap. Splitting by region shows whether a problem is limited to one region.
""", r'''
price_rows = pd.DataFrame({
    "SKU": train_sku,
    "Year": audit_year,
    "Month_Key": train_month_key,
    "Region": train_region.fillna("Missing"),
    "Price": price,
    "Revenue_Ratio": ratio,
})[is_latest & (price > 0)]

surcharge_months = price_rows["Month_Key"].between(202207, 202212)
reference_price = price_rows["Price"].where(~surcharge_months)
price_reference = reference_price.groupby([price_rows["SKU"], price_rows["Year"]]).transform("median")
# Fallback to the full-year median if a SKU has no 2022-H1 rows
price_reference = price_reference.fillna(price_rows.groupby(["SKU", "Year"])["Price"].transform("median"))
price_rows["Price_Ratio"] = price_rows["Price"] / price_reference

bins = [0, 0.5, 0.8, 0.9, 0.97, 1.03, 1.09, 2, 5, 20, 50, 200, np.inf]
labels = ["<0.5", "0.5-0.8", "0.8-0.9 (10-20% low)", "0.9-0.97", "~1", "1.03-1.09 (+6%)",
          "1.09-2", "2-5", "~10 (5-20)", "20-50", "~100 (50-200)", ">200"]
price_rows["Price_Bucket"] = pd.cut(price_rows["Price_Ratio"], bins=bins, labels=labels)

display(pd.crosstab(price_rows["Price_Bucket"], price_rows["Region"], margins=True))
''')

code("price_findings", """
Look closer at two patterns from the table. (1) Rows with price about 10 times the median: is revenue also 10 times (so revenue / (units x price) is still about 1)? (2) Rows 10 to 20 percent below the median: which region and months? Rows with the +6% bucket are also counted by month, because a 6% surcharge from July to December 2022 is a real event (EV-027), not an error; those rows are left out of `price_consistency_audit`. The cell also splits the revenue-ratio `~0.01` bucket into price x100 rows and the rest, so the two checks are not counted twice.
""", r'''
price_x10 = price_rows[price_rows["Price_Bucket"] == "~10 (5-20)"]
x10_revenue_consistent = (price_x10["Revenue_Ratio"] - 1).abs() < 0.01
print(f"Price ~x10 rows (dedup): {len(price_x10)}")
print("  by region:", price_x10["Region"].value_counts().to_dict())
print("  with revenue also x10 (ratio ~1):", x10_revenue_consistent.sum(),
      "| India among those:", (x10_revenue_consistent & (price_x10["Region"] == "India")).sum())

price_x100 = price_rows[price_rows["Price_Bucket"] == "~100 (50-200)"]
print(f"\nPrice ~x100 rows (dedup): {len(price_x100)}, by region:", price_x100["Region"].value_counts().to_dict())
rev_001_dedup = revenue_bucket[is_latest] == "~0.01"
rev_001_price_x100 = rev_001_dedup & rev_001_dedup.index.isin(price_x100.index)
print("  revenue ratio ~0.01 dedup rows:", rev_001_dedup.sum(),
      "| of which price x100:", rev_001_price_x100.sum(),
      "| remainder (units x100):", rev_001_dedup.sum() - rev_001_price_x100.sum())

price_low = price_rows[price_rows["Price_Bucket"] == "0.8-0.9 (10-20% low)"]
print(f"\nPrice 10-20% low rows (dedup): {len(price_low)}")
print("  by region:", price_low["Region"].value_counts().to_dict())
print("  by month:", price_low["Month_Key"].value_counts().sort_index().to_dict())

price_plus6 = price_rows[price_rows["Price_Bucket"] == "1.03-1.09 (+6%)"]
print(f"\nPrice +6% rows (dedup): {len(price_plus6)}, top months:",
      price_plus6["Month_Key"].value_counts().head(8).to_dict())
print("  of which in 2022-07 to 2022-12:", price_plus6["Month_Key"].between(202207, 202212).sum())
price_slight_low = price_rows[price_rows["Price_Bucket"] == "0.9-0.97"]
print(f"Price 0.9-0.97 rows (dedup): {len(price_slight_low)}, top months:",
      price_slight_low["Month_Key"].value_counts().head(5).to_dict())

real_surcharge = (price_rows["Price_Bucket"] == "1.03-1.09 (+6%)") & price_rows["Month_Key"].between(202207, 202212)
print(f"Rows explained by the real surcharge (left out of the export): {real_surcharge.sum():,}")
price_consistency_audit = price_rows[(price_rows["Price_Bucket"] != "~1") & ~real_surcharge].copy()
price_consistency_audit.insert(0, "Record_ID", train.loc[price_consistency_audit.index, "Record_ID"])
print(f"\nRows kept in price_consistency_audit: {len(price_consistency_audit):,}")
''')

# ---------------------------------------------------------------------------
code("sku_sets", """
Compare the SKUs in train (canonical form) with the SKUs in `sku_master`. SKUs only in the master may be new products with no history; SKUs only in train would have no product details.
""", r'''
train_sku_set = set(train_sku)
master_sku_set = set(sku["SKU_ID"].dropna())

print("Distinct canonical SKUs in train:", len(train_sku_set))
print("SKUs in sku_master:", len(master_sku_set), "| duplicated SKU_ID in master:", sku["SKU_ID"].duplicated().sum())
print("Train-only SKUs:", sorted(train_sku_set - master_sku_set))
master_only = sorted(master_sku_set - train_sku_set)
print("Master-only SKUs:", master_only)
display(sku[sku["SKU_ID"].isin(master_only)])
''', heading="## 10. SKU master vs train")

code("sku_lifecycle", """
Check sales against each SKU's life cycle: sales (units above 0, dedup rows) before `Launch_Date` or after `EOL_Date` would contradict the master.
""", r'''
master_dates = sku[["SKU_ID"]].copy()
for col in ["Launch_Date", "EOL_Date"]:
    parts = parse_year_month(sku[col])
    master_dates[col + "_Key"] = parts["year"] * 100 + parts["month"]

sales = pd.DataFrame({
    "SKU_ID": train_sku,
    "Month_Key": train_month_key,
    "Units": units,
})[is_latest & (units > 0)].merge(master_dates, on="SKU_ID", how="left")

before_launch = sales[sales["Month_Key"] < sales["Launch_Date_Key"]]
after_eol = sales[sales["Month_Key"] > sales["EOL_Date_Key"]]

print(f"Sales rows before Launch_Date: {len(before_launch)}")
print(before_launch.groupby("SKU_ID").agg(
    Rows=("Month_Key", "size"), First=("Month_Key", "min"), Last=("Month_Key", "max"), Launch=("Launch_Date_Key", "first")
))
print(f"\nSales rows after EOL_Date: {len(after_eol)}")
''')

code("sku_bu", """
Compare `Product_Family` and `Business_Unit` in train with the master for the same SKU (dedup rows, ignoring missing values). Also check inside the master that each family belongs to one business unit.
""", r'''
attrs = pd.DataFrame({
    "SKU_ID": train_sku,
    "Product_Family": train["Product_Family"],
    "Business_Unit": train["Business_Unit"],
})[is_latest].merge(sku[["SKU_ID", "Product_Family", "Business_Unit"]], on="SKU_ID", how="left", suffixes=("", "_Master"))

sku_master_rows = []
for col in ["Product_Family", "Business_Unit"]:
    mismatch = attrs[attrs[col].notna() & (attrs[col] != attrs[col + "_Master"])]
    print(f"{col}: {len(mismatch)} dedup rows differ from the master")
    if len(mismatch):
        summary = mismatch.groupby(["SKU_ID", col, col + "_Master"]).size().rename("Rows").reset_index()
        display(summary)
        for _, r in summary.iterrows():
            sku_master_rows.append({
                "Check": f"{col} differs from master", "SKU_ID": r["SKU_ID"], "Rows": r["Rows"],
                "Detail": f"train: {r[col]} | master: {r[col + '_Master']}",
            })

print("\nBusiness units per family in the master:")
print(sku.groupby("Product_Family")["Business_Unit"].value_counts().to_string())

for sku_id, g in before_launch.groupby("SKU_ID"):
    sku_master_rows.append({
        "Check": "Sales before Launch_Date", "SKU_ID": sku_id, "Rows": len(g),
        "Detail": f"sales {g['Month_Key'].min()} to {g['Month_Key'].max()}, launch {int(g['Launch_Date_Key'].iloc[0])}",
    })
sku_master_rows.append({"Check": "Sales after EOL_Date", "SKU_ID": "all", "Rows": len(after_eol), "Detail": ""})
for s in master_only:
    sku_master_rows.append({"Check": "In master, not in train", "SKU_ID": s, "Rows": 0,
                            "Detail": sku.loc[sku["SKU_ID"] == s, "Lifecycle_Status"].iloc[0]})
sku_master_audit = pd.DataFrame(sku_master_rows)
''')

# ---------------------------------------------------------------------------
code("test_checks", """
Check `test.csv`, the rows we must forecast. It should have no missing values, clean labels and one row per (Date, SKU_ID, Region) key.
""", r'''
test_keys = ["Date", "SKU_ID", "Region"]
test_checks = {
    "Rows": len(test),
    "Missing cells": test.isna().sum().sum(),
    "Values with leading or trailing spaces": complete_profile.loc[
        complete_profile["Dataset"] == "test", "Leading_Trailing_Space_Count"].sum(),
    "Duplicate (Date, SKU_ID, Region) keys": test.duplicated(test_keys).sum(),
    "SKU_IDs not in sku_master": (~test["SKU_ID"].isin(master_sku_set)).sum(),
    "Regions not among the 6 clean regions": (~test["Region"].isin(set(REGION_MAP.values()))).sum(),
    "Distinct SKUs": test["SKU_ID"].nunique(),
    "Distinct regions": test["Region"].nunique(),
    "Distinct channels": test["Sales_Channel"].nunique(),
    "Distinct customers": test["Customer_Name"].nunique(),
    "Series (SKU_ID, Region)": test.groupby(["SKU_ID", "Region"]).ngroups,
    "Months": test["Date"].nunique(),
}
print("Date range:", test["Date"].min(), "to", test["Date"].max())
test_audit = pd.Series(test_checks, name="Value").rename_axis("Check").reset_index()
display(test_audit)
''', heading="## 11. Test file")

code("test_history", """
Find test series with no sales history in train (cold start) and test rows that fall after the SKU's `EOL_Date` (these should be forecast as 0). Train series use the canonical SKU and mapped region from dedup rows.
""", r'''
train_series = set(zip(train_sku[is_latest & train_region.notna()], train_region[is_latest & train_region.notna()]))
test_series = test[["SKU_ID", "Region"]].drop_duplicates()
no_history = test_series[[s not in train_series for s in zip(test_series["SKU_ID"], test_series["Region"])]]

print(f"Test series with no train history: {len(no_history)}")
print(no_history.groupby("SKU_ID")["Region"].apply(list).to_string())

test_parts = parse_year_month(test["Date"])
test_month_key = test_parts["year"] * 100 + test_parts["month"]
test_eol = test_month_key.values > test[["SKU_ID"]].merge(master_dates, on="SKU_ID", how="left")["EOL_Date_Key"].values
print(f"\nTest rows after EOL_Date: {test_eol.sum()}")
print(test.loc[test_eol, "SKU_ID"].value_counts().to_string())

test_audit = pd.concat([test_audit, pd.DataFrame([
    {"Check": "Series with no train history", "Value": len(no_history)},
    {"Check": "Rows after EOL_Date", "Value": int(test_eol.sum())},
])], ignore_index=True)
''')

# ---------------------------------------------------------------------------
code("stockouts", """
Check `inventory_stockouts.csv`. We test (1) duplicate keys, (2) whether `Lost_Units = Requested + Carried_In - Shipped - Backordered` holds, (3) whether `Fill_Rate_Pct` equals `Shipped / (Requested + Carried_In) x 100` within 0.15 points, and (4) how many rows have no matching train row (canonical SKU, mapped region, dedup). Train rows with a missing region cannot be matched on region, so for unmatched stockout rows we also check whether a missing-region train row exists for the same SKU and month.
""", r'''
stk = stockouts.copy()
stk_num_cols = ["Requested_Units", "Carried_In_Units", "Shipped_Units", "Backordered_Units",
                "Lost_Units", "Fill_Rate_Pct", "Stockout_Days"]
stk[stk_num_cols] = stk[stk_num_cols].apply(pd.to_numeric)

stk_dup_keys = stk.duplicated(["Date", "SKU_ID", "Region"]).sum()
lost_expected = stk["Requested_Units"] + stk["Carried_In_Units"] - stk["Shipped_Units"] - stk["Backordered_Units"]
lost_ok = (stk["Lost_Units"] == lost_expected)

demand = stk["Requested_Units"] + stk["Carried_In_Units"]
fill_recomputed = stk["Shipped_Units"] / demand.where(demand > 0) * 100
fill_diff = stk["Fill_Rate_Pct"] - fill_recomputed
fill_ok = fill_diff.abs() <= 0.15

stk_parts = parse_year_month(stk["Date"])
stk_key = pd.MultiIndex.from_arrays([
    (stk_parts["year"] * 100 + stk_parts["month"]).astype(int), stk["SKU_ID"], stk["Region"]
])
train_key_units = (
    pd.DataFrame({"Month_Key": train_month_key, "SKU_ID": train_sku, "Region": train_region, "Units": units})
    [is_latest & train_region.notna()]
    .groupby(["Month_Key", "SKU_ID", "Region"])["Units"].sum(min_count=1)
)
stk_has_row = stk_key.isin(train_key_units.index)
stk_train_units = train_key_units.reindex(stk_key).values
stk_no_train = (~stk_has_row).sum()
# Rows with no known-region train row: does a train row with missing region exist for the same SKU and month?
null_region_keys = pd.MultiIndex.from_frame(
    pd.DataFrame({"Month_Key": train_month_key, "SKU_ID": train_sku})[is_latest & train_region.isna()]
).unique()
stk_month_sku = pd.MultiIndex.from_arrays([stk_key.get_level_values(0), stk_key.get_level_values(1)])
stk_null_region_candidate = (~stk_has_row) & stk_month_sku.isin(null_region_keys)
stk_no_train_any = (~stk_has_row & ~stk_null_region_candidate).sum()
stk_units_missing = (stk_has_row & np.isnan(stk_train_units)).sum()
stk_with_units = ~np.isnan(stk_train_units)

stockouts_audit = pd.DataFrame([
    {"Check": "Rows", "Value": len(stk)},
    {"Check": "Duplicate (Date, SKU_ID, Region) keys", "Value": stk_dup_keys},
    {"Check": "Lost_Units identity holds", "Value": lost_ok.sum()},
    {"Check": "Lost_Units identity fails", "Value": (~lost_ok).sum()},
    {"Check": "Rows where Fill_Rate can be computed", "Value": fill_recomputed.notna().sum()},
    {"Check": "Fill_Rate_Pct within 0.15 points", "Value": fill_ok.sum()},
    {"Check": "Fill_Rate_Pct off by more than 0.15 points", "Value": (fill_recomputed.notna() & ~fill_ok).sum()},
    {"Check": "Median (file minus recomputed) Fill_Rate points", "Value": f"{fill_diff.median():.2f}"},
    {"Check": "Rows with no matching train row (known region)", "Value": stk_no_train},
    {"Check": "  of which a missing-region train row exists for the same SKU and month", "Value": stk_null_region_candidate.sum()},
    {"Check": "  of which no missing-region candidate either", "Value": stk_no_train_any},
    {"Check": "Rows whose train row has missing Units_Sold", "Value": stk_units_missing},
    {"Check": "Rows where Shipped_Units equals train units", "Value": (stk_with_units & (stk["Shipped_Units"].values == stk_train_units)).sum()},
    {"Check": "Rows where Shipped_Units differs from train units", "Value": (stk_with_units & (stk["Shipped_Units"].values != stk_train_units)).sum()},
])
display(stockouts_audit)
print("Reason counts:")
print(stk["Reason"].value_counts().to_string())
''', heading="## 12. Inventory stockouts")

# ---------------------------------------------------------------------------
code("macro", """
Check `macro_indicators.csv`: duplicate months (and which columns differ), month coverage, missing cells, and values that look out of range.
""", r'''
mac = macro.copy()
indicator_cols = [c for c in mac.columns if c not in ["Date", "Year", "Month"]]
mac[indicator_cols] = mac[indicator_cols].apply(pd.to_numeric)

dup_dates = mac[mac["Date"].duplicated(keep=False)]
print("Duplicated months:", dup_dates["Date"].unique().tolist(), "| rows:", len(dup_dates),
      "| fully identical rows:", mac.duplicated().sum())
differing_cols = [c for c in mac.columns if dup_dates[c].nunique(dropna=False) > 1]
print("Columns that differ between the duplicated rows:", differing_cols)
display(dup_dates)

print("Distinct months:", mac["Date"].nunique(), "| from", mac["Date"].min(), "to", mac["Date"].max())
full_range = pd.period_range(mac["Date"].min(), mac["Date"].max(), freq="M").strftime("%Y-%m")
print("Months missing inside the range:", sorted(set(full_range) - set(mac["Date"])))

missing_cells = mac[indicator_cols].isna().stack()
missing_cells = missing_cells[missing_cells].reset_index()
missing_cells = pd.DataFrame({
    "Date": mac.loc[missing_cells["level_0"], "Date"].values,
    "Column": missing_cells["level_1"].values,
})
print(f"\nMissing indicator cells: {len(missing_cells)}")
display(missing_cells)
''', heading="## 13. Macro indicators")

code("macro_ranges", """
Look at the range of each indicator, then two specific checks: PMI values far from the rest, and the size of `Auto_Production_YoY_Pct` by year (a series stored as a fraction in some years and as a percent in others would show a jump in size).
""", r'''
display(mac[indicator_cols].describe().T[["min", "25%", "50%", "75%", "max"]])

pmi_outliers = mac.loc[mac["ISM_Manufacturing_PMI"] < 20, ["Date", "ISM_Manufacturing_PMI"]]
print("PMI below 20:")
print(pmi_outliers.to_string(index=False))

yoy_size = mac.groupby("Year")["Auto_Production_YoY_Pct"].agg(
    Mean_Absolute=lambda v: v.abs().mean(), Max_Absolute=lambda v: v.abs().max(), Months="size"
).round(3)
display(yoy_size)

macro_audit = pd.concat([
    pd.DataFrame([{"Check": "Duplicated month", "Date": d, "Column": c,
                   "Value": " vs ".join(dup_dates.loc[dup_dates["Date"] == d, c].astype(str))}
                  for d in dup_dates["Date"].unique() for c in differing_cols]),
    missing_cells.assign(Check="Missing cell", Value="missing"),
    pmi_outliers.rename(columns={"ISM_Manufacturing_PMI": "Value"}).assign(Check="PMI out of range", Column="ISM_Manufacturing_PMI"),
    mac.loc[mac["Year"] == "2019", ["Date", "Auto_Production_YoY_Pct"]]
    .rename(columns={"Auto_Production_YoY_Pct": "Value"})
    .assign(Check="YoY stored as fraction", Column="Auto_Production_YoY_Pct"),
], ignore_index=True)[["Check", "Date", "Column", "Value"]]
''')

# ---------------------------------------------------------------------------
code("events", """
Check `events_calendar.csv`: the date formats (from the date audit), events with no end date, the scope types, and whether every start date is on or before its end date.
""", r'''
display(date_audit[date_audit["Dataset"] == "events"])

open_ended = events[events["End_Date"].isna()]
print("Events with no End_Date:")
display(open_ended)

print("Scope_Type counts:", events["Scope_Type"].value_counts().to_dict())
print("Event_Type counts:", events["Event_Type"].value_counts().to_dict())

ev_start = pd.to_datetime(events["Start_Date"], format="ISO8601")
ev_end = pd.to_datetime(events["End_Date"], format="ISO8601")
start_after_end = ev_start > ev_end
print("Events with Start_Date after End_Date:", start_after_end.sum())

events_audit = pd.DataFrame([
    {"Check": "Events", "Value": len(events)},
    {"Check": "Start_Date in YYYY-MM-DD (day precision)", "Value": (date_shape(events["Start_Date"]) == "9999-99-99").sum()},
    {"Check": "Open-ended (no End_Date)", "Value": len(open_ended)},
    {"Check": "Start_Date after End_Date", "Value": start_after_end.sum()},
])
''', heading="## 14. Events calendar")

# ---------------------------------------------------------------------------
code("issue_register", """
Collect the main problems found above into one issue register, with the count measured in this run. This is the checklist for the cleaning notebook.
""", r'''
issue_register = pd.DataFrame([
    ("train", "Repeated Record_ID: extra rows", extra_rows),
    ("train", "Repeated Record_ID: extra rows that are exact copies", identical_extra_rows),
    ("train", "Repeated Record_ID: groups whose rows differ", differing_ids.sum()),
    ("train", "Date not in YYYY-MM format", non_standard_dates),
    ("train", "Date year 2062 (load year is 2026)", (train_dates["year"] == 2062).sum()),
    ("train", "Month column differs from Date", month_mismatch.sum()),
    ("train", "Region not a clean value (excluding missing)", label_variant_audit.loc[0, "Rows_Not_In_Clean_Set"]),
    ("train", "Region missing", train["Region"].isna().sum()),
    ("train", "Sales_Channel not a clean value", label_variant_audit.loc[1, "Rows_Not_In_Clean_Set"]),
    ("train", "Customer_Name not a clean value", label_variant_audit.loc[2, "Rows_Not_In_Clean_Set"]),
    ("train", "SKU_ID not canonical", sku_is_variant.sum()),
    ("train", "Product_Family missing", train["Product_Family"].isna().sum()),
    ("train", "SKU_Description missing", train["SKU_Description"].isna().sum()),
    ("train", "Units_Sold missing", train["Units_Sold"].isna().sum()),
    ("train", "Units_Sold is '-'", (train["Units_Sold"].str.strip() == "-").sum()),
    ("train", "Units_Sold with thousands separator", train["Units_Sold"].str.contains(",", na=False).sum()),
    ("train", "Units_Sold negative", (units < 0).sum()),
    ("train", "Revenue_USD missing", revenue.isna().sum()),
    ("train", "Revenue_USD missing and Units_Sold also missing", (revenue.isna() & units.isna()).sum()),
    ("train", "Units_Sold missing but rebuildable from revenue / price (dedup)", (rebuildable_units & is_latest).sum()),
    ("train", "Price 0 with units > 0 (dedup)", ((price == 0) & (units > 0) & is_latest).sum()),
    ("train", "Revenue ratio ~0.01 (dedup), excluding price x100 rows (units x100)", rev_001_dedup.sum() - rev_001_price_x100.sum()),
    ("train", "Revenue ratio ~0.1 (dedup)", revenue_buckets.loc["~0.1", "Dedup_Rows"] if "~0.1" in revenue_buckets.index else 0),
    ("train", "Revenue ratio ~10 (dedup)", revenue_buckets.loc["~10", "Dedup_Rows"] if "~10" in revenue_buckets.index else 0),
    ("train", "Price ~x100 vs SKU-year median (dedup)", len(price_x100)),
    ("train", "Price and revenue both ~x10, India (dedup)", (x10_revenue_consistent & (price_x10["Region"] == "India")).sum()),
    ("train", "Price 10-20% below SKU-year median (dedup)", len(price_low)),
    ("train", "Price +6% in 2022-07 to 2022-12, real surcharge (dedup)", price_plus6["Month_Key"].between(202207, 202212).sum()),
    ("sku_master vs train", "PMP-004 Business_Unit differs (dedup rows)",
     sku_master_audit.loc[(sku_master_audit["SKU_ID"] == "PMP-004") & sku_master_audit["Check"].str.startswith("Business_Unit"), "Rows"].sum()),
    ("sku_master vs train", "Sales before Launch_Date (dedup rows)", len(before_launch)),
    ("test", "Series with no train history", len(no_history)),
    ("test", "Rows after EOL_Date", int(test_eol.sum())),
    ("stockouts", "Fill_Rate_Pct off by more than 0.15 points", (fill_recomputed.notna() & ~fill_ok).sum()),
    ("stockouts", "Rows with no matching train row (known region)", stk_no_train),
    ("stockouts", "  of which a missing-region train row exists for the SKU and month", stk_null_region_candidate.sum()),
    ("stockouts", "Rows whose train row has missing Units_Sold", stk_units_missing),
    ("macro", "Duplicated month rows", len(dup_dates)),
    ("macro", "Missing indicator cells", len(missing_cells)),
    ("macro", "PMI out of range", len(pmi_outliers)),
    ("macro", "Auto_Production_YoY_Pct stored as fraction (2019 months)", (mac["Year"] == "2019").sum()),
    ("events", "Start_Date with day precision", events_audit.loc[1, "Value"]),
    ("events", "Open-ended events", len(open_ended)),
], columns=["File", "Issue", "Count"])
issue_register["Count"] = issue_register["Count"].astype(int)

display(issue_register)
''', heading="## 15. Export")

code("export", """
Write every audit table to `reports/audit/`. Only audit findings are written; no cleaned data is saved.
""", r'''
os.makedirs(OUTPUT_PATH, exist_ok=True)

exports = {
    "dataset_overview.csv": dataset_overview,
    "column_profiling.csv": complete_profile,
    "missing_value_audit.csv": missing_report,
    "date_format_audit.csv": date_audit,
    "duplicate_audit.csv": duplicate_report,
    "duplicate_record_diff_audit.csv": duplicate_record_diff_audit,
    "label_variant_audit.csv": label_variant_audit,
    "numeric_parse_audit.csv": numeric_parse_audit,
    "revenue_consistency_audit.csv": revenue_audit,
    "price_consistency_audit.csv": price_consistency_audit,
    "sku_master_audit.csv": sku_master_audit,
    "test_audit.csv": test_audit,
    "stockouts_audit.csv": stockouts_audit,
    "macro_audit.csv": macro_audit,
    "events_audit.csv": events_audit,
    "issue_register.csv": issue_register,
}

for filename, table in exports.items():
    table.to_csv(os.path.join(OUTPUT_PATH, filename), index=False, lineterminator="\n")
    print(f"{filename}: {len(table):,} rows")
''')

md(RESULTS.get("summary", "## 16. Summary of findings\n\nPending."))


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
