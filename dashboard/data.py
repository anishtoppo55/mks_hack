"""Data layer for the dashboard: loaders, forecast revenue, shared filters and the history + forecast timeline.

No streamlit import here, so every function is testable; dashboard/app.py wraps the loaders with st.cache_data.
All loaders read from data_root() (env var CELERIS_DASHBOARD_ROOT, default the workspace root) unless a root is given.
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ENV_ROOT = "CELERIS_DASHBOARD_ROOT"

HISTORY_START = pd.Timestamp("2019-01-01")
HISTORY_END = pd.Timestamp("2026-10-01")
FORECAST_START = pd.Timestamp("2026-11-01")
FORECAST_END = pd.Timestamp("2028-05-01")
FORECAST_MONTHS = 19
# timeline granularity (pandas resample frequency) -> period alias and months per full period
PERIODS = {"QS": "Q", "YS": "Y"}
PERIOD_MONTHS = {"QS": 3, "YS": 12}

# logical name -> path relative to the data root
FILES = {
    "clean_monthly": "data/processed/clean_monthly.parquet",
    "anomaly_register": "data/processed/anomaly_register.csv",
    "series_profile": "data/processed/series_profile.parquet",
    "sku_master_clean": "data/processed/sku_master_clean.parquet",
    "stockouts_clean": "data/processed/stockouts_clean.parquet",
    "macro_clean": "data/processed/macro_clean.parquet",
    "events_monthly": "data/processed/events_monthly.parquet",
    "backtest_predictions": "data/processed/backtest_predictions.parquet",
    "cold_start_base": "data/processed/cold_start_base.csv",
    "submission": "outputs/submission.csv",
    "forecast_quantiles": "outputs/forecast_quantiles.csv",
    "run_log": "outputs/runs/run_log.csv",
    "r5_settings": "outputs/runs/r5_level/settings.json",
    "cleaning_summary": "reports/cleaning/cleaning_summary.csv",
    "issue_register": "reports/audit/issue_register.csv",
    "dataset_overview": "reports/audit/dataset_overview.csv",
    "backtest_metrics": "reports/modeling/backtest_metrics.csv",
    "experiments": "reports/modeling/experiments.csv",
    "macro_lag_correlations": "reports/eda/macro_lag_correlations.csv",
    "macro_best_lag": "reports/eda/macro_best_lag.csv",
    "seasonal_index_region": "reports/eda/seasonal_index_region.csv",
    "seasonal_index_family_region": "reports/eda/seasonal_index_family_region.csv",
    # optional: written by `make quality` and the pipeline CLI, may be missing
    "data_quality": "reports/data_quality.json",
    "data_quality_checks": "reports/data_quality_checks.csv",
    "pipeline_manifest": "outputs/pipeline_manifest.json",
}
OPTIONAL = {"data_quality", "data_quality_checks", "pipeline_manifest"}

HISTORY_COLUMNS = [
    "Date", "SKU_ID", "Region", "Product_Family", "Business_Unit", "Customer_Name", "Sales_Channel",
    "Units_Sold", "Units_Demand", "Revenue_USD", "List_Price_USD",
    "Is_Stockout", "Possible_Constraint", "Is_COVID",
]
FLAG_COLUMNS = [
    "Date", "SKU_ID", "Region", "Units_Status", "Demand_Status",
    "Is_One_Off_Order", "Is_ERP_Migration",
]
KEY_COLUMNS = ["SKU_ID", "Region"]
DIMENSIONS = ["Product_Family", "SKU_ID", "Region", "Sales_Channel", "Customer_Name"]


def data_root() -> Path:
    """Data root: env var CELERIS_DASHBOARD_ROOT if set, else the workspace root."""
    env = os.environ.get(ENV_ROOT)
    return Path(env).expanduser().resolve() if env else ROOT


def path(name: str, root=None) -> Path:
    """Absolute path of a logical file name from FILES."""
    if name not in FILES:
        raise KeyError(f"{name} is not a dashboard input (dashboard.data.FILES)")
    return (Path(root) if root is not None else data_root()) / FILES[name]


def available(root=None) -> dict:
    """Logical name -> whether the file exists under the data root."""
    return {name: path(name, root).exists() for name in FILES}


def _require(name: str, root=None) -> Path:
    p = path(name, root)
    if not p.exists():
        raise FileNotFoundError(f"{name} not found at {p} (set {ENV_ROOT} to another data root)")
    return p


def _categorize(df: pd.DataFrame, max_share: float = 0.5, exclude=()) -> pd.DataFrame:
    """Convert string columns to category when they repeat enough to save memory."""
    for col in df.columns:
        if col in exclude:
            continue
        s = df[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            continue
        if s.dtype == object or pd.api.types.is_string_dtype(s.dtype):
            if len(s) and s.nunique(dropna=True) <= max_share * len(s):
                df[col] = s.astype("category")
    return df


def _month(s: pd.Series) -> pd.Series:
    """Parse YYYY-MM (or full dates) to month start timestamps."""
    out = pd.to_datetime(s, format="%Y-%m", errors="coerce")
    if out.isna().any():
        out = out.fillna(pd.to_datetime(s, errors="coerce"))
    return out.dt.to_period("M").dt.to_timestamp()


def read_csv(name: str, root=None) -> pd.DataFrame:
    """Read a required CSV from FILES."""
    return pd.read_csv(_require(name, root))


def read_parquet(name: str, root=None, columns=None) -> pd.DataFrame:
    """Read a required parquet file from FILES."""
    return pd.read_parquet(_require(name, root), columns=columns)


# loaders


def load_history(root=None) -> pd.DataFrame:
    """Cleaned monthly history (2019-01..2026-10), needed columns only, strings as category."""
    df = read_parquet("clean_monthly", root, columns=HISTORY_COLUMNS)
    return _categorize(df)


def load_history_flags(root=None) -> pd.DataFrame:
    """Status and flag columns of clean_monthly per (Date, SKU_ID, Region), strings as category."""
    df = read_parquet("clean_monthly", root, columns=FLAG_COLUMNS)
    return _categorize(df)


def load_forecast(root=None) -> pd.DataFrame:
    """Forecast quantiles with Units_Sold_Forecast from submission.csv.

    attrs['submission_mismatch'] counts rows where the submission differs from P50 (or is missing).
    """
    fq = read_csv("forecast_quantiles", root)
    fq["Date"] = _month(fq["Date"])
    sub = read_csv("submission", root)
    sub["Date"] = _month(sub["Date"])
    df = fq.merge(sub, on=["Date", "SKU_ID", "Region"], how="left", validate="one_to_one")
    mismatch = int((df["Units_Sold_Forecast"].isna() | (df["Units_Sold_Forecast"] != df["P50"])).sum())
    df = _categorize(df)
    df.attrs["submission_mismatch"] = mismatch
    df.attrs["submission_rows"] = len(sub)
    df.attrs["submission_total"] = float(sub["Units_Sold_Forecast"].sum())
    return df


def load_backtest(root=None) -> pd.DataFrame:
    """Backtest and holdout predictions (Origin, Date, fold, h, y, f_* per model)."""
    return _categorize(read_parquet("backtest_predictions", root))


def load_metrics(root=None) -> pd.DataFrame:
    """Backtest metrics by model, fold, level and group (WAPE, bias)."""
    return read_csv("backtest_metrics", root)


def load_anomalies(root=None) -> pd.DataFrame:
    """Anomaly register with Date parsed to month start and text columns as category."""
    df = read_csv("anomaly_register", root)
    df["Date"] = _month(df["Date"])
    return _categorize(df, exclude=("Record_ID",))


def load_series_profile(root=None) -> pd.DataFrame:
    """One row per (SKU_ID, Region) series: SB class, intermittency and flag counts."""
    return _categorize(read_parquet("series_profile", root))


def load_sku_master(root=None) -> pd.DataFrame:
    """Cleaned SKU master (lifecycle, launch and EOL dates, Replaces_SKU)."""
    return read_parquet("sku_master_clean", root)


def load_stockouts(root=None) -> pd.DataFrame:
    """Cleaned stockout records per month, SKU and region."""
    return _categorize(read_parquet("stockouts_clean", root))


def load_macro(root=None) -> pd.DataFrame:
    """Monthly macro indicators up to 2028-05."""
    return read_parquet("macro_clean", root)


def load_events(root=None) -> pd.DataFrame:
    """Events expanded to months with their scope."""
    return read_parquet("events_monthly", root)


def load_cold_start(root=None) -> pd.DataFrame:
    """Planned launches: successor, predecessor, launch and predecessor EOL months, base level and ramp factors."""
    df = read_csv("cold_start_base", root)
    for col in ("launch", "pred_EOL"):
        df[col] = _month(df[col])
    return df


def load_cleaning_summary(root=None) -> pd.DataFrame:
    """One row per cleaning issue with rows changed or flagged."""
    return read_csv("cleaning_summary", root)


def load_issue_register(root=None) -> pd.DataFrame:
    """Raw-data audit issue counts per file."""
    return read_csv("issue_register", root)


def load_dataset_overview(root=None) -> pd.DataFrame:
    """Raw dataset sizes, duplicates and missing cells."""
    return read_csv("dataset_overview", root)


def load_experiments(root=None) -> pd.DataFrame:
    """Modeling experiments with the keep or drop decision."""
    return read_csv("experiments", root)


def load_macro_lags(root=None) -> pd.DataFrame:
    """Macro indicator lag correlations per product family."""
    return read_csv("macro_lag_correlations", root)


def load_macro_best_lag(root=None) -> pd.DataFrame:
    """Best lag per family and indicator with the significance checks."""
    return read_csv("macro_best_lag", root)


def load_seasonal(kind: str = "region", root=None) -> pd.DataFrame:
    """Seasonal indexes, kind 'region' or 'family_region'."""
    return read_csv(f"seasonal_index_{kind}", root)


def load_run_log(root=None) -> pd.DataFrame:
    """One row per model run with WAPE, bias and forecast totals."""
    return read_csv("run_log", root)


def load_settings(root=None) -> dict:
    """Settings of the published r5_level run."""
    return json.loads(_require("r5_settings", root).read_text(encoding="utf-8"))


def load_optional_json(name: str, root=None) -> Optional[dict]:
    """Parsed JSON file from FILES, or None when it is missing."""
    p = path(name, root)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def load_optional_csv(name: str, root=None) -> Optional[pd.DataFrame]:
    """CSV file from FILES, or None when it is missing."""
    p = path(name, root)
    return pd.read_csv(p) if p.exists() else None


# forecast revenue


def price_reference(history: pd.DataFrame) -> pd.Series:
    """Last observed List_Price_USD per SKU (the 2026 price)."""
    h = history.dropna(subset=["List_Price_USD"])
    h = h.sort_values("Date", kind="stable")
    return h.groupby("SKU_ID", observed=True)["List_Price_USD"].last().rename("Price")


def forecast_revenue(forecast: pd.DataFrame, prices: pd.Series, sku_master: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Add Price, Price_Source and Revenue_P10/P50/P90 = quantile units x price.

    Revenue for 2027 and later is at 2026 prices (no price inflation is assumed).
    SKUs with no history price (cold-start successors) take the predecessor price via sku_master Replaces_SKU,
    else the median price of their Product_Family. attrs['price_fallback_rows'] counts rows using a fallback.
    """
    df = forecast.copy()
    sku = df["SKU_ID"].astype(str)
    price_map = {str(k): float(v) for k, v in prices.items()}
    price = sku.map(price_map)
    source = pd.Series(np.where(price.notna(), "history", None), index=df.index, dtype=object)

    if sku_master is not None and "Replaces_SKU" in sku_master:
        sm = sku_master.dropna(subset=["Replaces_SKU"])
        pred = dict(zip(sm["SKU_ID"].astype(str), sm["Replaces_SKU"].astype(str)))
        pred_price = sku.map(pred).map(price_map)
        use = price.isna() & pred_price.notna()
        price = price.where(~use, pred_price)
        source[use] = "predecessor"

    if price.isna().any() and "Product_Family" in df:
        fam = df["Product_Family"].astype(str)
        known = pd.DataFrame({"fam": fam, "sku": sku, "price": price}).dropna().drop_duplicates("sku")
        fam_median = known.groupby("fam")["price"].median()
        fam_price = fam.map(fam_median)
        use = price.isna() & fam_price.notna()
        price = price.where(~use, fam_price)
        source[use] = "family_median"

    df["Price"] = price.astype(float)
    df["Price_Source"] = pd.Categorical(source.fillna("missing"))
    for q in ("P10", "P50", "P90"):
        df[f"Revenue_{q}"] = df[q] * df["Price"]
    df.attrs["price_fallback_rows"] = int((df["Price_Source"] != "history").sum())
    return df


# shared filters


@dataclass(frozen=True)
class Filters:
    """Selected values per dimension; an empty tuple means all."""

    families: tuple = ()
    skus: tuple = ()
    regions: tuple = ()
    channels: tuple = ()
    customers: tuple = ()

    def by_column(self) -> dict:
        """Column name -> selected values, only for active dimensions."""
        pairs = zip(DIMENSIONS, (self.families, self.skus, self.regions, self.channels, self.customers))
        return {col: tuple(vals) for col, vals in pairs if vals}

    def is_empty(self) -> bool:
        return not self.by_column()


def series_keys(*frames: pd.DataFrame) -> pd.DataFrame:
    """Unique (SKU_ID, Region, Product_Family, Sales_Channel, Customer_Name) rows from history and forecast frames."""
    parts = []
    for f in frames:
        if f is None:
            continue
        cols = [c for c in DIMENSIONS if c in f.columns]
        parts.append(f[cols].astype(str).drop_duplicates())
    return pd.concat(parts, ignore_index=True).drop_duplicates().reset_index(drop=True)


def _isin(s: pd.Series, values) -> np.ndarray:
    return s.astype(str).isin([str(v) for v in values]).to_numpy() if isinstance(s.dtype, pd.CategoricalDtype) else s.isin(values).to_numpy()


def apply_filters(df: pd.DataFrame, filters: Filters, keys: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Filter a history, forecast, backtest, anomaly or stockout frame.

    Dimensions present as columns are filtered directly. Dimensions the frame lacks (for example Sales_Channel in
    backtest, or Customer_Name in stockouts) are filtered through the (SKU_ID, Region) series keys from `keys`
    (see series_keys). Without keys those dimensions are skipped. Rows with a missing Region match on SKU_ID only.
    """
    active = filters.by_column()
    if not active:
        return df
    mask = np.ones(len(df), dtype=bool)
    missing = {}
    for col, vals in active.items():
        if col in df.columns:
            mask &= _isin(df[col], vals)
        else:
            missing[col] = vals
    if missing and keys is not None:
        k = keys
        for col, vals in missing.items():
            if col in k.columns:
                k = k[k[col].isin([str(v) for v in vals])]
        if "SKU_ID" in df.columns and "Region" in df.columns:
            pairs = pd.MultiIndex.from_arrays([k["SKU_ID"], k["Region"]])
            sku = df["SKU_ID"].astype(object)
            reg = df["Region"].astype(object)
            frame_pairs = pd.MultiIndex.from_arrays([sku.astype(str), reg.astype(str)])
            match = frame_pairs.isin(pairs)
            no_region = reg.isna().to_numpy()
            match = np.where(no_region, sku.astype(str).isin(set(k["SKU_ID"])).to_numpy(), match)
            mask &= match & sku.notna().to_numpy()
        elif "SKU_ID" in df.columns:
            mask &= _isin(df["SKU_ID"], set(k["SKU_ID"]))
    return df[mask]


def filter_options(history: pd.DataFrame, forecast: pd.DataFrame, filters: Filters) -> dict:
    """Cascading option lists: each dimension's options are limited by the selections before it.

    Order: families, skus, regions, channels, customers. Returns a dict with those keys.
    """
    keys = series_keys(history, forecast)
    names = ["families", "skus", "regions", "channels", "customers"]
    selected = [filters.families, filters.skus, filters.regions, filters.channels, filters.customers]
    out = {}
    k = keys
    for name, col, sel in zip(names, DIMENSIONS, selected):
        out[name] = sorted(k[col].dropna().unique().tolist()) if col in k else []
        if sel and col in k:
            k = k[k[col].isin([str(v) for v in sel])]
    return out


# timeline and headline


def timeline(history: pd.DataFrame, forecast: pd.DataFrame, filters: Filters = Filters(), freq: str = "MS",
             keys: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """History and forecast on one axis.

    Columns: Date (period start), Part ('History' up to 2026-10, 'Forecast' from 2026-11), Units_Sold, Units_Demand,
    Revenue, P10, P50, P90, Revenue_P50, Months, Partial, Plot_Date. Each part is aggregated separately, so with
    freq='QS' or 'YS' a period that spans 2026-10/2026-11 appears once per part. Months counts the months of the
    part's window (2019-01..2026-10 or 2026-11..2028-05) inside the period, Partial is True when that is fewer than
    the period length, and Plot_Date is the midpoint of those months (Date itself for monthly), so a partial period
    is drawn on its own side of the boundary. Revenue_P50 is NaN unless the forecast went through forecast_revenue.
    Months with no rows inside each part's date range are filled with 0. `keys` (series_keys) is built when not given.
    """
    if keys is None and not filters.is_empty():
        keys = series_keys(history, forecast)
    h = apply_filters(history, filters, keys)
    f = apply_filters(forecast, filters, keys)
    h = h[h["Date"] <= HISTORY_END].assign(Revenue=h["Revenue_USD"])
    f = f[f["Date"] >= FORECAST_START]
    has_rev = "Revenue_P50" in f.columns
    hist_cols = ["Units_Sold", "Units_Demand", "Revenue"]
    fc_cols = ["P10", "P50", "P90"] + (["Revenue_P50"] if has_rev else [])

    def full_range(frame, start, end, cols):
        idx = pd.date_range(start, end, freq="MS")
        base = pd.DataFrame({"Date": idx})
        if not frame.empty:
            g = frame.groupby("Date", observed=True)[cols].sum().reset_index()
            base = base.merge(g, on="Date", how="left")
        for c in cols:
            if c not in base:
                base[c] = 0.0
        base[cols] = base[cols].fillna(0.0)
        if freq != "MS":
            base = base.set_index("Date")[cols].resample(freq).sum().reset_index()
        return base

    def coverage(frame, win_start, win_end):
        if freq == "MS":
            return frame.assign(Months=1, Partial=False, Plot_Date=frame["Date"])
        months = pd.Series(pd.date_range(win_start, win_end, freq="MS"))
        cov = (pd.DataFrame({"Date": months.dt.to_period(PERIODS[freq]).dt.start_time, "Month": months})
               .groupby("Date")["Month"].agg(["count", "min", "max"]).reset_index())
        end = cov["max"] + pd.offsets.MonthBegin(1)
        cov = pd.DataFrame({"Date": cov["Date"], "Months": cov["count"].astype(int),
                            "Partial": cov["count"] < PERIOD_MONTHS[freq],
                            "Plot_Date": cov["min"] + (end - cov["min"]) / 2})
        return frame.merge(cov, on="Date", how="left")

    hist_start = h["Date"].min() if not h.empty else HISTORY_START
    hp = coverage(full_range(h, hist_start, HISTORY_END, hist_cols), HISTORY_START, HISTORY_END).assign(Part="History")
    fp = coverage(full_range(f, FORECAST_START, FORECAST_END, fc_cols), FORECAST_START, FORECAST_END).assign(
        Part="Forecast")
    if not has_rev:
        fp["Revenue_P50"] = np.nan
    out = pd.concat([hp, fp], ignore_index=True)
    cols = ["Date", "Part", "Units_Sold", "Units_Demand", "Revenue", "P10", "P50", "P90", "Revenue_P50",
            "Months", "Partial", "Plot_Date"]
    return out[cols]


def period_label(date: pd.Timestamp, freq: str) -> str:
    """Name of the period starting at `date`: '2026-11' (MS), '2026-Q4' (QS) or '2026' (YS)."""
    if freq == "QS":
        return f"{date.year}-Q{date.quarter}"
    if freq == "YS":
        return f"{date.year}"
    return f"{date:%Y-%m}"


def covered_months(row) -> str:
    """Months a timeline row covers, e.g. '2026-11 to 2026-12 (2 months)' or '2026-10 (1 month)'."""
    first = max(row.Date, FORECAST_START if row.Part == "Forecast" else HISTORY_START)
    last = first + pd.DateOffset(months=int(row.Months) - 1)
    span = f"{first:%Y-%m}" if last == first else f"{first:%Y-%m} to {last:%Y-%m}"
    return f"{span} ({row.Months} month{'' if row.Months == 1 else 's'})"


def headline(forecast: pd.DataFrame, history: Optional[pd.DataFrame] = None) -> dict:
    """19-month P10/P50/P90 totals and, with history, P50 vs the last 19 months of history demand.

    Keys: months, P10, P50, P90, Revenue_P50 (None without forecast_revenue), history_demand, history_sold,
    change (P50 / history_demand - 1, None without history or when history demand is 0).
    """
    f = forecast[(forecast["Date"] >= FORECAST_START) & (forecast["Date"] <= FORECAST_END)]
    out = {
        "months": int(f["Date"].nunique()),
        "P10": float(f["P10"].sum()),
        "P50": float(f["P50"].sum()),
        "P90": float(f["P90"].sum()),
        "Revenue_P50": float(f["Revenue_P50"].sum()) if "Revenue_P50" in f.columns else None,
        "history_demand": None,
        "history_sold": None,
        "change": None,
    }
    if history is not None:
        start = HISTORY_END - pd.DateOffset(months=FORECAST_MONTHS - 1)
        h = history[(history["Date"] >= start) & (history["Date"] <= HISTORY_END)]
        demand = float(h["Units_Demand"].sum())
        out["history_demand"] = demand
        out["history_sold"] = float(h["Units_Sold"].sum())
        out["change"] = out["P50"] / demand - 1 if demand else None
    return out
