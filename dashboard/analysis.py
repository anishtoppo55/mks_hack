"""Pure computations for the optional views: macro sensitivity (what-if), procurement plan, planner exceptions.

No streamlit import, so every function is testable on synthetic frames.
"""
from typing import Optional

import numpy as np
import pandas as pd

from dashboard.data import FORECAST_END, FORECAST_START, HISTORY_END, KEY_COLUMNS

# indicators already expressed as a year-over-year rate; the others enter as their 12-month change
YOY_INDICATORS = {"Auto_Production_YoY_Pct"}
HOLDOUT_FOLD = "2025-03"


# macro sensitivity (what-if)


def family_yoy(history: pd.DataFrame) -> pd.DataFrame:
    """Like-for-like log YoY growth of Units_Demand per family and month (index Date, one column per family).

    Each month sums only the series that have Units_Demand in both the month and 12 months earlier, as in the EDA
    macro lag correlations (celeris_forecast/eda.py).
    """
    h = history[history["Date"] <= HISTORY_END]
    s = (h.assign(SKU_ID=h["SKU_ID"].astype(str), Region=h["Region"].astype(str),
                  Product_Family=h["Product_Family"].astype(str))
         .groupby(["Product_Family", "SKU_ID", "Region", "Date"], observed=True)["Units_Demand"]
         .sum(min_count=1))
    wide = s.unstack(["Product_Family", "SKU_ID", "Region"])
    months = pd.date_range(wide.index.min(), wide.index.max(), freq="MS")
    wide = wide.reindex(months)
    base = wide.shift(12)
    pair = wide.notna() & base.notna()
    cur = wide.where(pair).T.groupby(level="Product_Family").sum(min_count=1).T
    old = base.where(pair).T.groupby(level="Product_Family").sum(min_count=1).T
    out = np.log(cur / old.where(old > 0))
    out = out.replace([np.inf, -np.inf], np.nan)
    out.index.name = "Date"
    return out


def macro_regressor(macro: pd.DataFrame, indicator: str) -> pd.Series:
    """Monthly regressor of an indicator: its 12-month change, or the level for YoY indicators."""
    m = macro.set_index("Date")[indicator].sort_index()
    m = m.reindex(pd.date_range(m.index.min(), m.index.max(), freq="MS"))
    return m if indicator in YOY_INDICATORS else m.diff(12)


def covid_months(history: pd.DataFrame) -> pd.DatetimeIndex:
    """Months where any history row has Is_COVID set."""
    flagged = history.loc[history["Is_COVID"].astype(bool), "Date"]
    return pd.DatetimeIndex(sorted(flagged.unique()))


def fit_line(y: pd.Series, x: pd.Series) -> dict:
    """OLS of y on x over the months where both are present: slope, intercept, R2 and n."""
    j = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    n = len(j)
    if n < 3 or j["x"].var() == 0:
        return {"Slope": np.nan, "Intercept": np.nan, "R2": np.nan, "N": n}
    slope, intercept = np.polyfit(j["x"], j["y"], 1)
    resid = j["y"] - (intercept + slope * j["x"])
    ss_tot = ((j["y"] - j["y"].mean()) ** 2).sum()
    r2 = 1 - (resid ** 2).sum() / ss_tot if ss_tot > 0 else np.nan
    return {"Slope": float(slope), "Intercept": float(intercept), "R2": float(r2), "N": n}


def macro_sensitivity(yoy: pd.DataFrame, macro: pd.DataFrame, best_lag: pd.DataFrame, indicator: str,
                      exclude: Optional[pd.DatetimeIndex] = None, lag_col: str = "Best_Lag_ExCOVID") -> pd.DataFrame:
    """Per family: regress log YoY demand (family_yoy) on the indicator regressor at the family's best lag.

    Months in `exclude` (COVID) and months whose year-ago base is in `exclude` are left out. Returns one row per
    family with Indicator, Lag, Survives, Corr_EDA (the EDA correlation at that lag), Slope, Intercept, R2 and N.
    Slope is the change in log demand per point of the regressor.
    """
    x = macro_regressor(macro, indicator)
    drop = pd.DatetimeIndex([]) if exclude is None else pd.DatetimeIndex(exclude)
    drop = drop.union(drop + pd.DateOffset(months=12))
    bl = best_lag[best_lag["Indicator"] == indicator].set_index("Product_Family")
    corr_col = "Corr_ExCOVID" if lag_col == "Best_Lag_ExCOVID" else "Corr_Full"
    rows = []
    for fam in yoy.columns:
        if fam not in bl.index:
            continue
        lag = int(bl.loc[fam, lag_col])
        y = yoy[fam].drop(drop, errors="ignore")
        fit = fit_line(y, x.shift(lag))
        rows.append({"Product_Family": fam, "Indicator": indicator, "Lag": lag,
                     "Survives": bool(bl.loc[fam, "Survives"]) if "Survives" in bl else None,
                     "Corr_EDA": float(bl.loc[fam, corr_col]) if corr_col in bl else np.nan, **fit})
    return pd.DataFrame(rows, columns=["Product_Family", "Indicator", "Lag", "Survives", "Corr_EDA", "Slope",
                                       "Intercept", "R2", "N"])


def apply_shift(forecast: pd.DataFrame, sensitivity: pd.DataFrame, shift: float,
                start: pd.Timestamp = FORECAST_START) -> pd.DataFrame:
    """Scale P10/P50/P90 by Factor = exp(Slope x shift x k) from the month the shift reaches demand (start + Lag).

    The shift is a step change in the indicator from `start`. For a level indicator it raises the 12-month change by
    `shift` for one year, which moves the demand level once by exp(Slope x shift) for the rest of the window (k = 1).
    For a YoY indicator (YOY_INDICATORS, read from the Indicator column) the regressor stays shifted, so every
    12-month step compounds: k = 1 for months lag..lag+11, 2 from lag+12, and so on.
    Families without a fitted slope keep Factor 1. Adds Factor and Base_P10/P50/P90.
    """
    df = forecast.copy()
    s = sensitivity.dropna(subset=["Slope"]).set_index("Product_Family")
    fam = df["Product_Family"].astype(str)
    slope = fam.map(s["Slope"]).fillna(0.0)
    lag = fam.map(s["Lag"]).fillna(0).astype(int)
    months = (df["Date"].dt.year - start.year) * 12 + (df["Date"].dt.month - start.month)
    yoy = fam.isin(s.index[s["Indicator"].isin(YOY_INDICATORS)]).to_numpy() if "Indicator" in s else False
    steps = np.where(months >= lag, np.where(yoy, (months - lag) // 12 + 1, 1), 0)
    df["Factor"] = np.exp(slope * shift * steps)
    for q in ("P10", "P50", "P90"):
        df[f"Base_{q}"] = df[q]
        df[q] = df[q] * df["Factor"]
    return df


# procurement plan


def procurement_plan(forecast: pd.DataFrame, by=("SKU_ID",), freq: str = "MS") -> pd.DataFrame:
    """P50, P90 and Safety_Stock = P90 - P50 per group and month (freq 'MS') or quarter ('QS').

    Quantiles are summed over the series in a group, so a group P90 is the sum of series P90 (a conservative
    buy quantity, larger than the P90 of the group total).
    """
    by = list(by)
    f = forecast[(forecast["Date"] >= FORECAST_START) & (forecast["Date"] <= FORECAST_END)].copy()
    for c in by:
        f[c] = f[c].astype(str)
    f["Period"] = f["Date"].dt.to_period("Q" if freq == "QS" else "M").astype(str)
    out = f.groupby(by + ["Period"], observed=True)[["P50", "P90"]].sum().reset_index()
    out["Safety_Stock"] = out["P90"] - out["P50"]
    return out.sort_values(by + ["Period"]).reset_index(drop=True)


# planner exceptions

REASONS = {
    "CHANGE": "P50 of the next 12 months vs Units_Demand of the last 12 months beyond the change threshold",
    "WIDE_BAND": "(P90 - P10) / P50 over the 19 months above the band threshold",
    "EOL_IN_WINDOW": "SKU end of life between 2026-11 and 2028-05 (forecast set to 0 after EOL)",
    "COLD_START": "no Units_Demand history (new SKU or region)",
    "DORMANT": "no order for at least the dormant threshold months at the end of history",
    "HIGH_WAPE": "holdout (fold 2025-03) WAPE of f_final_round above the WAPE threshold",
    "MANY_ANOMALIES": "anomaly register rows for the series at or above the anomaly threshold",
}
DEFAULT_THRESHOLDS = {"change": 0.5, "band": 1.2, "dormant_months": 6, "wape": 0.6, "wape_min_actual": 50,
                      "anomalies": 50}


def _keyed(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in KEY_COLUMNS:
        out[c] = out[c].astype(str)
    return out


def series_exceptions(forecast: pd.DataFrame, history: pd.DataFrame, series_profile: pd.DataFrame,
                      sku_master: pd.DataFrame, backtest: pd.DataFrame, anomalies: pd.DataFrame,
                      thresholds: Optional[dict] = None) -> pd.DataFrame:
    """One row per forecast series (SKU_ID, Region) that needs review, with reason codes from REASONS.

    Columns: SKU_ID, Region, Product_Family, Hist_12m, P50_12m, Change, Band, EOL_Date, Months_Since_Last_Order,
    Holdout_WAPE, Anomaly_Rows, Reasons (comma separated codes), N_Reasons. Sorted by N_Reasons then P50_19m.
    """
    th = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    f = _keyed(forecast[(forecast["Date"] >= FORECAST_START) & (forecast["Date"] <= FORECAST_END)])
    next12 = f["Date"] < FORECAST_START + pd.DateOffset(months=12)
    g = f.groupby(KEY_COLUMNS, observed=True)
    out = pd.DataFrame({
        "Product_Family": g["Product_Family"].first().astype(str),
        "P50_19m": g["P50"].sum(),
        "P50_12m": f[next12].groupby(KEY_COLUMNS, observed=True)["P50"].sum(),
        "Band": (g["P90"].sum() - g["P10"].sum()) / g["P50"].sum().replace(0, np.nan),
    })
    out["P50_12m"] = out["P50_12m"].fillna(0.0)

    h = _keyed(history[history["Date"] <= HISTORY_END])
    last12 = h["Date"] > HISTORY_END - pd.DateOffset(months=12)
    hist_any = h.groupby(KEY_COLUMNS, observed=True)["Units_Demand"].sum(min_count=1)
    out["Hist_12m"] = h[last12].groupby(KEY_COLUMNS, observed=True)["Units_Demand"].sum()
    out["Hist_12m"] = out["Hist_12m"].fillna(0.0)
    out["Change"] = out["P50_12m"] / out["Hist_12m"].where(out["Hist_12m"] > 0) - 1
    has_history = hist_any.reindex(out.index).fillna(0) > 0

    sm = sku_master.assign(SKU_ID=sku_master["SKU_ID"].astype(str)).set_index("SKU_ID")["EOL_Date"]
    out["EOL_Date"] = pd.to_datetime(out.index.get_level_values("SKU_ID").map(sm))

    sp = _keyed(series_profile).set_index(KEY_COLUMNS)["Months_Since_Last_Order"]
    out["Months_Since_Last_Order"] = sp.reindex(out.index)

    b = backtest[backtest["fold"].astype(str) == HOLDOUT_FOLD]
    b = _keyed(b[KEY_COLUMNS + ["y", "f_final_round"]])
    b = b.assign(e=(b["y"].astype(float) - b["f_final_round"].astype(float)).abs(), y=b["y"].astype(float))
    bs = b.groupby(KEY_COLUMNS, observed=True)[["e", "y"]].sum()
    wape = bs["e"] / bs["y"].where(bs["y"] > 0)
    out["Holdout_Actual"] = bs["y"].reindex(out.index)
    out["Holdout_WAPE"] = wape.reindex(out.index)

    a = _keyed(anomalies.dropna(subset=KEY_COLUMNS))
    out["Anomaly_Rows"] = a.groupby(KEY_COLUMNS, observed=True).size().reindex(out.index).fillna(0).astype(int)

    flags = pd.DataFrame(index=out.index)
    flags["CHANGE"] = out["Change"].abs() > th["change"]
    flags["WIDE_BAND"] = out["Band"] > th["band"]
    flags["EOL_IN_WINDOW"] = out["EOL_Date"].between(FORECAST_START, FORECAST_END)
    flags["COLD_START"] = ~has_history
    flags["DORMANT"] = out["Months_Since_Last_Order"] >= th["dormant_months"]
    flags["HIGH_WAPE"] = (out["Holdout_WAPE"] > th["wape"]) & (out["Holdout_Actual"] >= th["wape_min_actual"])
    flags["MANY_ANOMALIES"] = out["Anomaly_Rows"] >= th["anomalies"]
    flags = flags.fillna(False).astype(bool)
    out["Reasons"] = flags.apply(lambda r: ", ".join(c for c in REASONS if r[c]), axis=1)
    out["N_Reasons"] = flags.sum(axis=1).astype(int)
    out = out[out["N_Reasons"] > 0].reset_index()
    cols = ["SKU_ID", "Region", "Product_Family", "Reasons", "N_Reasons", "Hist_12m", "P50_12m", "Change", "Band",
            "P50_19m", "EOL_Date", "Months_Since_Last_Order", "Holdout_WAPE", "Holdout_Actual", "Anomaly_Rows"]
    return out[cols].sort_values(["N_Reasons", "P50_19m"], ascending=[False, False]).reset_index(drop=True)


def csv_bytes(df: pd.DataFrame) -> bytes:
    """CSV export with month dates as YYYY-MM."""
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m")
    return out.to_csv(index=False, lineterminator="\n").encode("utf-8")
