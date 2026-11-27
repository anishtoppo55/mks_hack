"""Stage clean: port of notebooks/02_cleaning.ipynb.

The step functions are the notebook's *_fn cells, unchanged in logic. `run(paths)` replaces the
apply cells, keeps the notebook asserts as recorded runtime checks and writes the same files as
the notebook's export cell:

data/processed/clean_monthly.parquet, sku_master_clean.parquet, stockouts_clean.parquet,
macro_clean.parquet, events_clean.parquet, events_monthly.parquet, anomaly_register.csv and
reports/cleaning/cleaning_summary.csv.

The anomaly register is module state (`register`), as in the notebook: each step clears its own
entries with `reset_step`, and `run` clears the whole register first.
"""
import difflib
import re

import numpy as np
import pandas as pd

from . import io
from .quality import Checks

FIRST_MONTH = pd.Timestamp("2019-01-01")
LAST_MONTH = pd.Timestamp("2026-10-01")
KEY = ["Date", "SKU_ID", "Region"]

FILES = {
    "train": "train.csv",
    "test": "test.csv",
    "sku": "sku_master.csv",
    "stockouts": "inventory_stockouts.csv",
    "macro": "macro_indicators.csv",
    "events": "events_calendar.csv",
}


# ---------------------------------------------------------------------------
# Load
def load_raw(paths):
    """Read every CSV as text; empty or blank cells become NaN, the text 'NA' stays (North America)."""
    raw = {}
    for name, filename in FILES.items():
        df = pd.read_csv(paths.raw(filename), dtype=str, keep_default_na=False)
        raw[name] = df.replace(r"^\s*$", np.nan, regex=True)
    return raw


# ---------------------------------------------------------------------------
# Issues and anomaly register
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


# ---------------------------------------------------------------------------
# Dates (issues #2, #3, #4)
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


# ---------------------------------------------------------------------------
# Duplicate records (issue #1)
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


# ---------------------------------------------------------------------------
# Labels and master data (issues #5, #6, #8, #9, #10, #11, #29)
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


def customer_key(name):
    return re.sub(r"[^a-z]", "", name.lower().replace(" inc.", ""))


def build_customer_mapping(raw_names, clean_customers):
    """Map each raw customer name to a clean one: exact after normalising, else difflib (cutoff 0.8)."""
    customer_keys = {customer_key(c): c for c in clean_customers}
    mapping_rows = []
    for raw_name in raw_names:
        key = customer_key(raw_name)
        scores = sorted((difflib.SequenceMatcher(None, key, k).ratio(), k) for k in customer_keys)[::-1]
        if key in customer_keys:
            clean, method = customer_keys[key], "exact after normalising"
        else:
            match = difflib.get_close_matches(key, list(customer_keys), n=1, cutoff=0.8)
            clean, method = (customer_keys[match[0]], "fuzzy match") if match else (raw_name, "no match")
        mapping_rows.append({"Raw": raw_name, "Clean": clean, "Method": method,
                             "Best_Similarity": round(scores[0][0], 3), "Second_Similarity": round(scores[1][0], 3)})
    return pd.DataFrame(mapping_rows).sort_values(["Clean", "Method", "Raw"]).reset_index(drop=True)


def standardise_labels(df, customer_mapping):
    """Canonical SKU_ID, Region, Sales_Channel and Customer_Name; log every changed value."""
    step = "05a labels"
    reset_step(step)
    customer_map = dict(zip(customer_mapping["Raw"], customer_mapping["Clean"]))
    out = df.copy()
    rules = [
        ("SKU_ID", canon_sku, 5, "Canonicalised to AAA-NNN"),
        ("Region", canon_region, 6, "Mapped alias or case variant to clean region"),
        ("Sales_Channel", canon_channel, 8, "Mapped variant to clean channel"),
        ("Customer_Name", lambda s: s.map(customer_map), 9, "Mapped variant to clean customer"),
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


# ---------------------------------------------------------------------------
# Region recovery (issue #7)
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


def recover_regions(df, info=None):
    """Assign a region to missing-region rows by gap matching, with an SKU + customer fallback.

    If `info` is a dict it receives `region_dropped`, `region_methods` and `region_gaps`
    (the notebook kept these as globals).
    """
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

    region_dropped = out.loc[collided]
    out = out.drop(index=not_found.union(collided))
    if info is not None:
        info["region_dropped"] = region_dropped
        info["region_methods"] = method.value_counts()
        info["region_gaps"] = gaps
    return out


# ---------------------------------------------------------------------------
# Units, price and revenue (issues #12 to #22, #24, #25)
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


# ---------------------------------------------------------------------------
# Product life cycle (issue #30)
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


# ---------------------------------------------------------------------------
# Stockouts and unconstrained demand (issues #26, #27, #28)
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


def apply_unconstrained_demand(sales, stk, reference, master, info=None):
    """Units_Demand from the stockout file (business rule 7). If `info` is a dict it receives `demand_stats`."""
    step = "09b demand"
    reset_step(step)
    out = sales.reset_index(drop=True)
    out["Source"] = "train"
    out["Units_Demand"] = out["Units_Sold"]
    stk_cols = KEY + ["Requested_Units", "Shipped_Units", "Backordered_Units"]

    # Match stockout rows to sales rows (each stockout key must hit at most one sales row)
    matched = out[KEY].reset_index().merge(stk[stk_cols], on=KEY)
    if matched.duplicated(KEY).any():
        raise ValueError("a stockout key matches more than one sales row")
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
    if target.duplicated(KEY).any():
        raise ValueError("a back-order target key matches more than one sales row")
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

    if info is not None:
        info["demand_stats"] = {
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


# ---------------------------------------------------------------------------
# One row per Date, SKU and Region, and the monthly grid (issue #23)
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


def build_monthly_grid(keys, master, reference, info=None):
    """Full monthly grid per series. If `info` is a dict it receives `grid_position`."""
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
    if info is not None:
        info["grid_position"] = position[added].value_counts()
    return grid[columns]


# ---------------------------------------------------------------------------
# Macro indicators (issues #31 to #34)
def clean_macro(mac):
    step = "11 macro"
    reset_step(step)
    out = mac.copy()
    out["Date"] = pd.to_datetime(out["Date"].str.strip(), format="%Y-%m")
    indicators = [c for c in out.columns if c not in ["Date", "Year", "Month"]]
    out[indicators] = out[indicators].astype(float)

    dup = out[out["Date"].duplicated(keep=False)]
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


# ---------------------------------------------------------------------------
# Events calendar (issue #35)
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


# ---------------------------------------------------------------------------
# Export
def build_cleaning_summary(anomaly_register):
    """One row per issue: audit count, register rows and the three most common actions."""
    top_actions = (anomaly_register.groupby(["Issue_ID", "Action"]).size().rename("n").reset_index()
                   .sort_values(["Issue_ID", "n"], ascending=[True, False])
                   .groupby("Issue_ID").head(3)
                   .groupby("Issue_ID")["Action"].agg("; ".join))
    return ISSUES.reset_index().assign(
        Rows_Changed_Or_Flagged=lambda d: d["Issue_ID"].map(anomaly_register.groupby("Issue_ID").size()).fillna(0).astype(int),
        Action=lambda d: d["Issue_ID"].map(top_actions).fillna(""),
    )[["Issue_ID", "Issue", "File", "Category", "Rows_Before", "Rows_Changed_Or_Flagged", "Action"]]


OUTPUT_TABLES = ["clean_monthly.parquet", "sku_master_clean.parquet", "stockouts_clean.parquet",
                 "macro_clean.parquet", "events_clean.parquet", "events_monthly.parquet"]


def run(paths, checks=None):
    """Run the cleaning stage and write its outputs. Returns row counts per output file."""
    checks = checks if checks is not None else Checks("clean")
    register.clear()
    raw = load_raw(paths)
    train_raw = raw["train"].copy()
    test = raw["test"]

    # dates
    sales_dated = parse_dates(train_raw)
    d = sales_dated["Date"]
    checks.check("dates: every Date parsed", d.notna().all(), int(d.isna().sum()), 0)
    checks.check("dates: range 2019-01 to 2026-10", d.min() == FIRST_MONTH and d.max() == LAST_MONTH,
                 f"{d.min():%Y-%m} to {d.max():%Y-%m}", "2019-01 to 2026-10")
    checks.check("dates: 94 distinct months", d.nunique() == 94, int(d.nunique()), 94)
    checks.check("dates: month start", (d.dt.day == 1).all(), int((d.dt.day != 1).sum()), 0)
    checks.check("dates: Year agrees with Date", (sales_dated["Year"] == d.dt.year).all(),
                 int((sales_dated["Year"] != d.dt.year).sum()), 0)
    checks.check("dates: Month agrees with Date", (sales_dated["Month"] == d.dt.month).all(),
                 int((sales_dated["Month"] != d.dt.month).sum()), 0)
    checks.check("dates: Load_Timestamp parsed", sales_dated["Load_Timestamp"].notna().all(),
                 int(sales_dated["Load_Timestamp"].isna().sum()), 0)

    # duplicates
    sales_dedup = drop_duplicate_records(sales_dated)
    del sales_dated
    dc = register_counts("04 duplicates")
    checks.check("dedup: Record_ID unique", sales_dedup["Record_ID"].is_unique,
                 int(sales_dedup["Record_ID"].duplicated().sum()), 0)
    checks.check("dedup: 244,566 rows after dedup", len(sales_dedup) == 244_566, len(sales_dedup), 244_566)
    checks.check("dedup: 3 drop types, 3,682 rows dropped", len(dc) == 3 and dc["Rows"].sum() == 3_682,
                 f"{len(dc)} types, {int(dc['Rows'].sum())} rows", "3 types, 3682 rows")

    # labels and master data
    test_regions = sorted(test["Region"].unique())
    test_channels = sorted(test["Sales_Channel"].unique())
    test_customers = sorted(test["Customer_Name"].unique())
    master_skus = set(raw["sku"]["SKU_ID"])
    customer_mapping = build_customer_mapping(sales_dedup["Customer_Name"].dropna().unique(), test_customers)
    sku_master_clean = fix_sku_master(raw["sku"])
    sales_labeled = fill_from_master(standardise_labels(sales_dedup, customer_mapping), sku_master_clean)
    del sales_dedup
    sl = sales_labeled
    checks.check("labels: every SKU in sku_master", sl["SKU_ID"].isin(master_skus).all(),
                 int((~sl["SKU_ID"].isin(master_skus)).sum()), 0)
    checks.check("labels: regions are test regions or missing", sl["Region"].dropna().isin(test_regions).all(),
                 int((~sl["Region"].dropna().isin(test_regions)).sum()), 0)
    checks.check("labels: channels are test channels", sl["Sales_Channel"].isin(test_channels).all(),
                 int((~sl["Sales_Channel"].isin(test_channels)).sum()), 0)
    checks.check("labels: customers are test customers", sl["Customer_Name"].isin(test_customers).all(),
                 int((~sl["Customer_Name"].isin(test_customers)).sum()), 0)
    attrs = ["Product_Family", "Business_Unit", "SKU_Description"]
    checks.check("labels: family, business unit and description filled", sl[attrs].notna().all().all(),
                 int(sl[attrs].isna().sum().sum()), 0)
    pmp = sku_master_clean.loc[sku_master_clean["SKU_ID"] == "PMP-004", "Business_Unit"]
    checks.check("labels: PMP-004 business unit is Advanced Manufacturing", (pmp == "Advanced Manufacturing").all(),
                 ", ".join(pmp.astype(str)), "Advanced Manufacturing")
    n_bu = int(sku_master_clean.groupby("Product_Family")["Business_Unit"].nunique().max())
    checks.check("labels: one business unit per family", n_bu == 1, n_bu, 1)

    # region recovery
    region_info = {}
    sales_regions = recover_regions(sales_labeled, region_info)
    del sales_labeled
    sr = sales_regions
    checks.check("regions: no missing region", sr["Region"].notna().all(), int(sr["Region"].isna().sum()), 0)
    checks.check("regions: every region is a test region", sr["Region"].isin(test_regions).all(),
                 int((~sr["Region"].isin(test_regions)).sum()), 0)
    checks.check("regions: Date-SKU-Region keys unique", not sr.duplicated(KEY).any(), int(sr.duplicated(KEY).sum()), 0)
    methods = region_info["region_methods"]
    collisions = int(methods[methods.index.str.contains("dropped")].sum())
    checks.check("regions: dropped collision rows match the register", len(region_info["region_dropped"]) == collisions,
                 len(region_info["region_dropped"]), collisions)

    # values
    sales_parsed = parse_numbers(sales_regions)
    checks.check("values: every unit price parsed", sales_parsed[["Unit_Price_USD"]].notna().all().all(),
                 int(sales_parsed["Unit_Price_USD"].isna().sum()), 0)
    price_reference, _ = build_price_reference(sales_parsed)
    sales_priced = add_list_price(sales_parsed, price_reference)
    del sales_parsed
    checks.check("values: every row has a list price", sales_priced["List_Price_USD"].notna().all(),
                 int(sales_priced["List_Price_USD"].isna().sum()), 0)
    sales_classified = sales_priced.assign(Value_Class=classify_values(sales_priced))
    del sales_priced
    sales_price_fixed = (sales_classified.pipe(fix_price_x100).pipe(fix_india_x10)
                         .pipe(fix_eur_price).pipe(fix_zero_price))
    del sales_classified
    sales_units_fixed = sales_price_fixed.pipe(rebuild_missing_units).pipe(fix_unit_scale)
    del sales_price_fixed
    sales_values = sales_units_fixed.pipe(fix_revenue).pipe(fix_negative_units)
    del sales_units_fixed
    sales_values = flag_value_events(sales_values)

    v = sales_values
    known = v["Units_Sold"].notna()
    checks.check("values: known units not negative", (v.loc[known, "Units_Sold"] >= 0).all(),
                 int((v.loc[known, "Units_Sold"] < 0).sum()), 0)
    checks.check("values: known units are whole", (v.loc[known, "Units_Sold"] % 1 == 0).all(),
                 int((v.loc[known, "Units_Sold"] % 1 != 0).sum()), 0)
    full = known & v["Revenue_USD"].notna() & (v["Units_Sold"] > 0)
    rel_error = (v.loc[full, "Revenue_USD"] - v.loc[full, "Units_Sold"] * v.loc[full, "Unit_Price_USD"]).abs() / v.loc[full, "Revenue_USD"]
    checks.check("values: revenue equals units x price within 1%", (rel_error < 0.01).all(), float(rel_error.max()), "< 0.01")
    price_ratio = v.loc[v["Units_Sold"] > 0, "Unit_Price_USD"] / v.loc[v["Units_Sold"] > 0, "List_Price_USD"]
    checks.check("values: price within 0.8 to 1.25 of list price", price_ratio.between(0.8, 1.25).all(),
                 f"{price_ratio.min():.3f} to {price_ratio.max():.3f}", "0.8 to 1.25")
    checks.check("values: zero-unit rows have price 0", (v.loc[v["Units_Sold"] == 0, "Unit_Price_USD"] == 0).all(),
                 int((v.loc[v["Units_Sold"] == 0, "Unit_Price_USD"] != 0).sum()), 0)
    checks.check("values: exactly one one-off order", v["Is_One_Off_Order"].sum() == 1, int(v["Is_One_Off_Order"].sum()), 1)

    # life cycle
    sales_lifecycle, sku_master_clean = fix_launch_dates(sales_values, sku_master_clean)
    del sales_values
    lc = sales_lifecycle.merge(sku_master_clean[["SKU_ID", "Launch_Date", "EOL_Date"]], on="SKU_ID")
    n_before = int(((lc["Date"] < lc["Launch_Date"]) & (lc["Units_Sold"] > 0)).sum())
    checks.check("lifecycle: no sale before launch", n_before == 0, n_before, 0)
    n_after = int((lc["Date"] > lc["EOL_Date"]).sum())
    checks.check("lifecycle: no row after EOL", n_after == 0, n_after, 0)
    bss = sku_master_clean.loc[sku_master_clean["SKU_ID"] == "BSS-018", "Launch_Date"]
    checks.check("lifecycle: BSS-018 launch moved to 2025-02", (bss == "2025-02-01").all(),
                 ", ".join(bss.dt.strftime("%Y-%m")), "2025-02")
    del lc

    # stockouts and demand
    stockouts_clean = clean_stockouts(raw["stockouts"])
    s = stockouts_clean
    lost_ok = (s["Lost_Units"] == s["Requested_Units"] + s["Carried_In_Units"] - s["Shipped_Units"] - s["Backordered_Units"])
    checks.check("stockouts: Lost_Units identity holds", lost_ok.all(), int((~lost_ok).sum()), 0)
    checks.check("stockouts: keys unique", not s.duplicated(KEY).any(), int(s.duplicated(KEY).sum()), 0)
    checks.check("stockouts: SKUs and regions are clean",
                 s["SKU_ID"].isin(master_skus).all() and s["Region"].isin(test_regions).all(),
                 int((~s["SKU_ID"].isin(master_skus)).sum() + (~s["Region"].isin(test_regions)).sum()), 0)

    sales_demand = apply_unconstrained_demand(sales_lifecycle, stockouts_clean, price_reference, sku_master_clean)
    del sales_lifecycle
    d = sales_demand
    checks.check("demand: Units_Demand not negative", (d["Units_Demand"].dropna() >= 0).all(),
                 int((d["Units_Demand"].dropna() < 0).sum()), 0)
    stock = d[d["Is_Stockout"]].merge(stockouts_clean[KEY + ["Requested_Units", "Shipped_Units"]], on=KEY)
    check = stock[stock["Requested_Units"] >= stock["Shipped_Units"]]
    checks.check("demand: demand >= shipped where requested >= shipped",
                 (check["Units_Demand"] >= check["Shipped_Units"]).all(),
                 int((check["Units_Demand"] < check["Shipped_Units"]).sum()), 0)
    covered = pd.MultiIndex.from_frame(stockouts_clean[KEY]).isin(pd.MultiIndex.from_frame(d[KEY]))
    checks.check("demand: every stockout key has a sales row", covered.all(), int((~covered).sum()), 0)
    checks.check("demand: customers and channels are clean",
                 d["Customer_Name"].isin(test_customers).all() and d["Sales_Channel"].isin(test_channels).all(),
                 int((~d["Customer_Name"].isin(test_customers)).sum() + (~d["Sales_Channel"].isin(test_channels)).sum()), 0)
    plain = d["Units_Sold"].notna() & ~d["Backorder_Adjusted"] & ~d["Is_Stockout"]
    checks.check("demand: demand equals units sold outside stockout and back-order months",
                 d.loc[plain, "Units_Demand"].equals(d.loc[plain, "Units_Sold"]),
                 int((d.loc[plain, "Units_Demand"] != d.loc[plain, "Units_Sold"]).sum()), 0)
    del stock, check

    # aggregate and grid
    clean_keys = aggregate_to_key(sales_demand)
    checks.check("aggregate: keys unique", not clean_keys.duplicated(KEY).any(), int(clean_keys.duplicated(KEY).sum()), 0)
    checks.check("aggregate: units total preserved",
                 bool(np.isclose(clean_keys["Units_Sold"].sum(), sales_demand["Units_Sold"].sum())),
                 float(clean_keys["Units_Sold"].sum()), float(sales_demand["Units_Sold"].sum()))
    del sales_demand
    clean_monthly = build_monthly_grid(clean_keys, sku_master_clean, price_reference)

    cm = clean_monthly
    checks.check("grid: keys unique", not cm.duplicated(KEY).any(), int(cm.duplicated(KEY).sum()), 0)
    checks.check("grid: regions are the 6 test regions", set(cm["Region"]) == set(test_regions),
                 sorted(set(cm["Region"])), sorted(test_regions))
    checks.check("grid: every SKU in sku_master", cm["SKU_ID"].isin(master_skus).all(),
                 int((~cm["SKU_ID"].isin(master_skus)).sum()), 0)
    checks.check("grid: date range 2019-01 to 2026-10", cm["Date"].min() == FIRST_MONTH and cm["Date"].max() == LAST_MONTH,
                 f"{cm['Date'].min():%Y-%m} to {cm['Date'].max():%Y-%m}", "2019-01 to 2026-10")
    unk = cm["Units_Status"].isin(["unknown_units", "missing_row"])
    checks.check("grid: unknown and missing units are NaN", cm.loc[unk, "Units_Sold"].isna().all(),
                 int(cm.loc[unk, "Units_Sold"].notna().sum()), 0)
    checks.check("grid: missing rows have no demand", cm.loc[cm["Units_Status"] == "missing_row", "Units_Demand"].isna().all(),
                 int(cm.loc[cm["Units_Status"] == "missing_row", "Units_Demand"].notna().sum()), 0)
    same_missing = cm["Demand_Status"].eq("missing_row") == cm["Units_Status"].eq("missing_row")
    checks.check("grid: Demand_Status and Units_Status agree on missing rows", same_missing.all(), int((~same_missing).sum()), 0)
    dunk = cm["Demand_Status"].isin(["unknown_units", "missing_row"])
    checks.check("grid: unknown demand is NaN", cm.loc[dunk, "Units_Demand"].isna().all(),
                 int(cm.loc[dunk, "Units_Demand"].notna().sum()), 0)
    zo = cm.loc[cm["Demand_Status"] == "zero_order", "Units_Demand"]
    checks.check("grid: zero_order demand is 0", (zo == 0).all(), int((zo != 0).sum()), 0)
    checks.check("grid: demand not negative", (cm["Units_Demand"].dropna() >= 0).all(),
                 int((cm["Units_Demand"].dropna() < 0).sum()), 0)
    n_non_grid = len(cm[cm["Source"] != "grid"])
    checks.check("grid: every aggregated key kept", n_non_grid == len(clean_keys), n_non_grid, len(clean_keys))
    test_series = test[["SKU_ID", "Region"]].drop_duplicates()
    clean_series = cm[["SKU_ID", "Region"]].drop_duplicates()
    no_history = test_series.merge(clean_series, how="left", indicator=True).query("_merge == 'left_only'")
    checks.check("grid: only the 10 cold-start test series lack history",
                 set(no_history["SKU_ID"]) == {"PMP-020", "PTC-029", "THM-012"} and len(no_history) == 10,
                 f"{len(no_history)} series: {sorted(no_history['SKU_ID'].unique())}", "10 series: PMP-020, PTC-029, THM-012")
    del clean_keys

    # macro
    macro_clean = clean_macro(raw["macro"])
    mc = macro_clean
    checks.check("macro: 113 unique months", len(mc) == 113 and mc["Date"].is_unique, len(mc), 113)
    checks.check("macro: range 2019-01 to 2028-05",
                 mc["Date"].min() == pd.Timestamp("2019-01-01") and mc["Date"].max() == pd.Timestamp("2028-05-01"),
                 f"{mc['Date'].min():%Y-%m} to {mc['Date'].max():%Y-%m}", "2019-01 to 2028-05")
    checks.check("macro: no month gaps", (mc["Date"].diff().dropna().dt.days.between(28, 31)).all(),
                 int((~mc["Date"].diff().dropna().dt.days.between(28, 31)).sum()), 0)
    checks.check("macro: no missing values", mc.notna().all().all(), int(mc.isna().sum().sum()), 0)
    checks.check("macro: PMI between 35 and 70", mc["ISM_Manufacturing_PMI"].between(35, 70).all(),
                 f"{mc['ISM_Manufacturing_PMI'].min()} to {mc['ISM_Manufacturing_PMI'].max()}", "35 to 70")

    # events
    events_clean = clean_events(raw["events"])
    events_monthly = expand_events(events_clean)
    n_ev = int(events_monthly["Event_ID"].nunique())
    checks.check("events: 68 events, each with month rows", n_ev == len(events_clean) == 68, n_ev, 68)
    share = events_monthly["Share_Of_Month_Active"]
    checks.check("events: share in (0, 1]", (share > 0).all() and (share <= 1).all(),
                 f"{share.min()} to {share.max()}", "(0, 1]")
    checks.check("events: no event ends before it starts", (events_clean["Start_Date"] <= events_clean["End_Date"]).all(),
                 int((events_clean["Start_Date"] > events_clean["End_Date"]).sum()), 0)
    cust_scope = events_clean.loc[events_clean["Scope_Type"] == "Customer", ["Scope_Customer", "Scope_Region"]]
    checks.check("events: customer scopes split", cust_scope.notna().all().all(), int(cust_scope.isna().sum().sum()), 0)

    # export
    anomaly_register = register_frame()
    cleaning_summary = build_cleaning_summary(anomaly_register)
    outputs = {
        "clean_monthly.parquet": clean_monthly,
        "sku_master_clean.parquet": sku_master_clean,
        "stockouts_clean.parquet": stockouts_clean,
        "macro_clean.parquet": macro_clean,
        "events_clean.parquet": events_clean,
        "events_monthly.parquet": events_monthly,
    }
    counts = {}
    for filename, table in outputs.items():
        path = io.write_parquet(table, paths.data_processed / filename)
        back = pd.read_parquet(path)
        checks.check(f"export: {filename} reads back with the same shape", back.shape == table.shape,
                     list(back.shape), list(table.shape))
        counts[filename] = len(table)
        del back
    io.write_csv(anomaly_register, paths.data_processed / "anomaly_register.csv")
    io.write_csv(cleaning_summary, paths.reports_cleaning / "cleaning_summary.csv")
    counts["anomaly_register.csv"] = len(anomaly_register)
    counts["cleaning_summary.csv"] = len(cleaning_summary)
    missing_issues = sorted(set(range(1, 36)) - set(anomaly_register["Issue_ID"]))
    checks.check("export: every issue 1 to 35 in the register", not missing_issues, missing_issues, [])
    register.clear()
    return counts
