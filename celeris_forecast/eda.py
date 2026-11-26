"""Stage eda: the parts of notebooks/03_eda.ipynb that write tables.

Outputs (same content as the notebook): reports/eda/seasonal_index_region.csv,
seasonal_index_family_region.csv, intermittency_by_series.csv, powertrain_trend.csv,
macro_lag_correlations.csv, macro_best_lag.csv, launch_curves.csv and
data/processed/series_profile.parquet. Charts and print-only cells are left out. The cells kept
are setup, load, lzo_apply (the working target y), season_region, season_family, intermittency,
powertrain, powertrain_family, macro_prep, macro_xcorr, macro_best, launch_pairs,
series_profile and asserts (as recorded runtime checks).
"""
import numpy as np
import pandas as pd

from . import io
from .quality import Checks

FIRST_MONTH = pd.Timestamp("2019-01-01")
LAST_MONTH = pd.Timestamp("2026-10-01")
KEY = ["Date", "SKU_ID", "Region"]
SERIES = ["SKU_ID", "Region"]
LAST_MI = (LAST_MONTH.year - 2019) * 12 + LAST_MONTH.month - 1

W13 = np.r_[0.5, np.ones(11), 0.5] / 12
EXCL = pd.to_datetime(["2022-11-01", "2022-12-01", "2023-01-01"])
IND = ["ISM_Manufacturing_PMI", "Auto_Production_YoY_Pct", "Vehicle_Inventory_Days", "Raw_Material_Cost_Index",
       "New_Vehicle_Orders_Index", "Industrial_Util_Rate_Pct", "Fuel_Price_Index", "EV_Adoption_Index"]
WIN = {"Full": lambda i: np.ones(len(i), bool),
       "ExCOVID": lambda i: ~((i >= "2020-01-01") & (i <= "2021-06-01")),
       "2021H2_2022": lambda i: (i >= "2021-07-01") & (i <= "2022-12-01"),
       "2023_2026": lambda i: i >= "2023-01-01"}
EDA_FILES = ["seasonal_index_region.csv", "seasonal_index_family_region.csv", "intermittency_by_series.csv",
             "powertrain_trend.csv", "macro_lag_correlations.csv", "macro_best_lag.csv", "launch_curves.csv"]


def month_index(dates):
    return (dates.dt.year - 2019) * 12 + dates.dt.month - 1


def modal_gap(mis):
    gaps = np.diff(mis)
    if len(gaps) == 0:
        return np.nan
    vals, counts = np.unique(gaps, return_counts=True)
    return vals[np.argmax(counts)]


# ---------------------------------------------------------------------------
# Seasonality
def ratio_to_ma(df, group_cols):
    t = df.groupby(group_cols + ["Date"]).agg(cells=("y", "size"), known=("y", "count"), y=("y", "sum")).reset_index()
    t["y_s"] = t["y"] * t["cells"] / t["known"]
    t["ma"] = t.groupby(group_cols)["y_s"].transform(
        lambda s: s.rolling(13, center=True).apply(lambda w: np.dot(w, W13), raw=True))
    t["ratio"] = t["y_s"] / t["ma"]
    return t


def seasonal_index(t, group_cols):
    s = t[(t["Date"] >= "2021-03-01") & ~t["Date"].isin(EXCL) & t["ratio"].notna()].copy()
    s["Month"] = s["Date"].dt.month
    idx = s.groupby(group_cols + ["Month"])["ratio"].agg(Index="mean", N_Years="count").reset_index()
    idx["Index"] = idx["Index"] / idx.groupby(group_cols)["Index"].transform("mean")
    return idx


# ---------------------------------------------------------------------------
# Intermittency
def series_stats(d):
    yv = d["y"].to_numpy()
    nz = yv[yv > 0]
    mis = d.loc[d["y"] > 0, "mi"].to_numpy()
    n = len(yv)
    return pd.Series({"n_months": n, "n_demand_months": len(nz), "zero_share": 1 - len(nz) / n, "ADI": n / len(nz),
                      "CV2": (nz.std() / nz.mean()) ** 2, "Order_Cycle": modal_gap(mis),
                      "Months_Since_Last_Order": LAST_MI - mis.max(), "Total_Demand": yv.sum(),
                      "Last12_Demand": d.loc[d["Date"] >= "2025-11-01", "y"].sum()})


def intermittency_table(cm, yk, test_series):
    span = cm[yk].copy()
    first_pos = span[span["y"] > 0].groupby(SERIES)["mi"].min().rename("first_pos_mi")
    span = span.merge(first_pos, left_on=SERIES, right_index=True, how="inner")
    span = span[span["mi"] >= span["first_pos_mi"]]
    inter = span.groupby(SERIES)[["y", "mi", "Date"]].apply(series_stats).reset_index()
    inter["SB_Class"] = np.select(
        [(inter["ADI"] < 1.32) & (inter["CV2"] < 0.49), (inter["ADI"] < 1.32), (inter["CV2"] < 0.49)],
        ["smooth", "erratic", "intermittent"], "lumpy")
    inter = inter.merge(cm.groupby(SERIES)["Product_Family"].first(), left_on=SERIES, right_index=True)
    inter["In_Test"] = pd.MultiIndex.from_frame(inter[SERIES]).isin(pd.MultiIndex.from_frame(test_series))
    inter["Order_Cycle"] = inter["Order_Cycle"].fillna(0).astype(int)
    return inter[["SKU_ID", "Region", "Product_Family", "n_months", "n_demand_months", "zero_share", "ADI", "CV2", "SB_Class",
                  "Order_Cycle", "Months_Since_Last_Order", "Total_Demand", "Last12_Demand", "In_Test"]]


# ---------------------------------------------------------------------------
# EV vs ICE
def scaled_units(cm, keys):
    """Coverage-scaled annual units per group: the known total of each month and group divided by its known-cell share."""
    g = cm.groupby(keys + ["Date"]).agg(cells=("y", "size"), known=("y", "count"), Units_Known=("y", "sum")).reset_index()
    g["Units"] = np.where(g["known"] > 0, g["Units_Known"] * g["cells"] / g["known"].clip(lower=1), 0.0)
    return g


def powertrain_trend(cm):
    ptm = scaled_units(cm, ["Year", "Powertrain_Application"])
    pt = ptm.groupby(["Year", "Powertrain_Application"]).agg(Units=("Units", "sum"), Units_Known=("Units_Known", "sum"),
                                                              cells=("cells", "sum"), known=("known", "sum")).reset_index()
    pt["Coverage_pct"] = pt["known"] / pt["cells"] * 100
    pt = pt.drop(columns=["cells", "known"])
    act = cm[cm["y"] > 0].groupby(["Year", "Powertrain_Application"])["SKU_ID"].nunique().rename("Active_SKUs").reset_index()
    pt = pt.merge(act, on=["Year", "Powertrain_Application"])
    pt["Units_per_SKU"] = pt["Units"] / pt["Active_SKUs"]
    jo = ptm[ptm["Date"].dt.month <= 10].groupby(["Year", "Powertrain_Application"])["Units"].sum().unstack()
    pt_w = pt.pivot(index="Year", columns="Powertrain_Application", values="Units")
    yoy = pt_w.pct_change() * 100
    yoy.loc[2026] = (jo.loc[2026] / jo.loc[2025] - 1) * 100
    pt["YoY_pct"] = [yoy.loc[r.Year, r.Powertrain_Application] for r in pt.itertuples()]
    pt["Share_pct"] = pt["Units"] / pt.groupby("Year")["Units"].transform("sum") * 100

    pfm = scaled_units(cm, ["Year", "Product_Family", "Powertrain_Application"])
    G3 = ["Year", "Product_Family", "Powertrain_Application"]
    pf = pfm.groupby(G3).agg(Units=("Units", "sum"), Units_Known=("Units_Known", "sum"), cells=("cells", "sum"), known=("known", "sum")).reset_index()
    pf["Coverage_pct"] = pf["known"] / pf["cells"] * 100
    pf = pf.drop(columns=["cells", "known"])
    pfa = cm[cm["y"] > 0].groupby(G3)["SKU_ID"].nunique().rename("Active_SKUs").reset_index()
    pf = pf.merge(pfa, on=G3, how="left")
    pf["Units_per_SKU"] = pf["Units"] / pf["Active_SKUs"]
    pf = pf.sort_values(["Product_Family", "Powertrain_Application", "Year"])
    pf["YoY_pct"] = pf.groupby(["Product_Family", "Powertrain_Application"])["Units"].pct_change() * 100
    pf.loc[pf["Year"] == 2026, "YoY_pct"] = np.nan
    trend = pd.concat([pt.assign(Product_Family="All"), pf], ignore_index=True)[
        ["Year", "Product_Family", "Powertrain_Application", "Units", "Units_Known", "Coverage_pct", "YoY_pct", "Active_SKUs", "Units_per_SKU"]]
    trend["Year_Complete"] = trend["Year"] < 2026
    return trend


# ---------------------------------------------------------------------------
# Macro lead and lag
def macro_correlations(cm, macro):
    cm["y_lag12"] = cm.groupby(SERIES)["y"].shift(12)
    pair = cm["y"].notna() & cm["y_lag12"].notna()
    lfl = cm[pair].groupby(["Product_Family", "Date"]).agg(cur=("y", "sum"), base=("y_lag12", "sum"))
    dem = np.log(lfl["cur"] / lfl["base"]).unstack("Product_Family")
    mx = macro.set_index("Date")[IND]
    X = mx.diff(12)
    X["Auto_Production_YoY_Pct"] = mx["Auto_Production_YoY_Pct"]
    rows = []
    for fam in dem.columns:
        for ind in IND:
            for k in range(7):
                j = pd.concat([dem[fam].rename("d"), X[ind].shift(k).rename("x")], axis=1).dropna()
                j = j[j.index <= LAST_MONTH]
                r = {"Product_Family": fam, "Indicator": ind, "Lag": k}
                for w, f in WIN.items():
                    jj = j[f(j.index)]
                    r[f"Corr_{w}"] = jj["d"].corr(jj["x"])
                    r[f"N_{w}"] = len(jj)
                rows.append(r)
    xc = pd.DataFrame(rows)
    return xc[["Product_Family", "Indicator", "Lag", "Corr_Full", "Corr_ExCOVID", "Corr_2021H2_2022", "Corr_2023_2026",
               "N_Full", "N_ExCOVID", "N_2021H2_2022", "N_2023_2026"]]


def best(df, col):
    i = df.groupby(["Product_Family", "Indicator"])[col].apply(lambda s: s.abs().idxmax())
    return df.loc[i.values]


def macro_best_lag(xc):
    bf = best(xc, "Corr_Full")[["Product_Family", "Indicator", "Lag", "Corr_Full", "N_Full"]].rename(columns={"Lag": "Best_Lag_Full"})
    be = best(xc, "Corr_ExCOVID")[["Product_Family", "Indicator", "Lag", "Corr_ExCOVID", "N_ExCOVID", "Corr_Full",
                                    "Corr_2021H2_2022", "Corr_2023_2026"]] \
        .rename(columns={"Lag": "Best_Lag_ExCOVID", "Corr_Full": "Corr_Full_Same_Lag"})
    mb = bf.merge(be, on=["Product_Family", "Indicator"])
    mb["Threshold_ExCOVID"] = 2 / np.sqrt(mb["N_ExCOVID"])
    mb["Significant_ExCOVID"] = mb["Corr_ExCOVID"].abs() > mb["Threshold_ExCOVID"]
    mb["Same_Sign_Halves"] = (np.sign(mb["Corr_2021H2_2022"]) == np.sign(mb["Corr_ExCOVID"])) & \
        (np.sign(mb["Corr_2023_2026"]) == np.sign(mb["Corr_ExCOVID"])) & (np.sign(mb["Corr_Full_Same_Lag"]) == np.sign(mb["Corr_ExCOVID"]))
    mb["Min_Abs_Windows"] = mb[["Corr_2021H2_2022", "Corr_2023_2026"]].abs().min(axis=1)
    mb["Survives"] = mb["Significant_ExCOVID"] & mb["Same_Sign_Halves"] & (mb["Min_Abs_Windows"] >= 0.3)
    return mb


# ---------------------------------------------------------------------------
# Launch curves
def launch_curves_table(cm, sku, yk):
    """Returns (launch_curves, last_cust); last_cust is the latest customer and channel per series."""
    pairs = sku[sku["Replaces_SKU"].notna()][["SKU_ID", "Replaces_SKU", "Launch_Date"]].rename(columns={"SKU_ID": "succ", "Replaces_SKU": "pred"})
    pairs = pairs.merge(sku[["SKU_ID", "EOL_Date"]].rename(columns={"SKU_ID": "pred", "EOL_Date": "pred_EOL"}), on="pred")
    hist_skus = set(cm["SKU_ID"])
    hist_pairs = pairs[pairs["succ"].isin(hist_skus)].sort_values("succ").reset_index(drop=True)
    sm_sku = cm[yk].groupby(["SKU_ID", "Date"])["y"].sum()
    last_cust = cm.sort_values("Date").groupby(SERIES)[["Customer_Name", "Sales_Channel"]].last().reset_index()
    curves = []
    for p in hist_pairs.itertuples():
        L = p.Launch_Date
        s, q = sm_sku.loc[p.succ], sm_sku.loc[p.pred]
        lvl = q[(q.index >= L - pd.DateOffset(months=12)) & (q.index < L)].mean()
        rel = lambda ser: ((ser.index.year - L.year) * 12 + ser.index.month - L.month)
        sr = pd.Series(s.to_numpy(), index=rel(s))
        qr = pd.Series(q.to_numpy(), index=rel(q))
        name = f"{p.pred}->{p.succ}"
        for k in range(-24, 37):
            su, pu = sr.get(k, np.nan), qr.get(k, np.nan)
            curves.append({"pair": name, "months_since_launch": k, "successor_units": su, "predecessor_units": pu,
                           "predecessor_level": lvl, "normalised": su / lvl if pd.notna(su) else np.nan})
    return pd.DataFrame(curves), last_cust


# ---------------------------------------------------------------------------
# Series profile
PROFILE_FLAGS = ["Was_Negative", "Likely_Zero_Order", "Is_ERP_Migration", "Possible_Constraint", "Is_Stockout",
                 "Backorder_Adjusted", "Is_One_Off_Order", "Region_Recovered", "Is_Before_Launch"]


def series_profile(cm, yk, inter, last_cust, cold, test, sku):
    fc = cm.groupby(SERIES)[PROFILE_FLAGS].sum().add_prefix("n_")
    fc["n_unknown_y"] = cm.assign(u=~yk).groupby(SERIES)["u"].sum()
    first_last = cm.groupby(SERIES)["Date"].agg(First_Date="min", Last_Date="max")
    prof = inter.merge(last_cust, on=SERIES, how="left").merge(fc, left_on=SERIES, right_index=True) \
        .merge(first_last, left_on=SERIES, right_index=True)
    prof["Has_History"] = True
    cold_rows = cold[SERIES].merge(test.groupby(SERIES)[["Product_Family", "Customer_Name", "Sales_Channel"]].first().reset_index(), on=SERIES)
    cold_rows["SB_Class"] = "no_history"
    cold_rows["Has_History"] = False
    cold_rows["In_Test"] = True
    prof = pd.concat([prof, cold_rows], ignore_index=True)
    prof = prof.merge(sku[["SKU_ID", "Powertrain_Application", "Size_Class", "Launch_Date", "EOL_Date", "Replaces_SKU"]], on="SKU_ID", how="left")
    for c in [c for c in prof.columns if c.startswith("n_") and c not in ("n_months", "n_demand_months")]:
        prof[c] = prof[c].fillna(0).astype(int)
    prof["In_Test"] = prof["In_Test"].astype(bool)
    return prof


def load_inputs(paths):
    cm = pd.read_parquet(paths.upstream("data/processed/clean_monthly.parquet"))
    sku = pd.read_parquet(paths.upstream("data/processed/sku_master_clean.parquet"))
    macro = pd.read_parquet(paths.upstream("data/processed/macro_clean.parquet"))
    test = pd.read_csv(paths.raw("test.csv"))
    test["Date"] = pd.to_datetime(test["Date"], format="%Y-%m")
    return cm, sku, macro, test


def run(paths, checks=None):
    """Run the EDA stage and write its tables. Returns row counts per output file."""
    checks = checks if checks is not None else Checks("eda")
    out = paths.reports_eda
    cm, sku, macro, test = load_inputs(paths)

    # load
    cm = cm.merge(sku[["SKU_ID", "Powertrain_Application", "Size_Class", "Launch_Date", "EOL_Date", "Replaces_SKU"]],
                  on="SKU_ID", how="left", validate="many_to_one")
    cm = cm.sort_values(SERIES + ["Date"]).reset_index(drop=True)
    cm["mi"] = month_index(cm["Date"])
    gaps = int((cm.groupby(SERIES)["mi"].diff().dropna() != 1).sum())
    checks.check("load: grid has no gaps inside a series", gaps == 0, gaps, 0)
    hist_series = cm[SERIES].drop_duplicates()
    test_series = test[SERIES].drop_duplicates()
    cold = test_series.merge(hist_series, how="left", indicator=True).query("_merge == 'left_only'")

    # lzo_apply: working target y
    lzo = cm["Likely_Zero_Order"]
    cm["y"] = cm["Units_Demand"]
    cm.loc[lzo, "y"] = 0.0
    yk = cm["y"].notna()

    counts = {}

    def save(df, name):
        io.write_csv(df, out / name)
        counts[name] = len(df)

    # seasonality
    rr = ratio_to_ma(cm, ["Region"])
    save(seasonal_index(rr, ["Region"]), "seasonal_index_region.csv")
    rf = ratio_to_ma(cm, ["Product_Family", "Region"])
    save(seasonal_index(rf, ["Product_Family", "Region"]), "seasonal_index_family_region.csv")
    del rr, rf

    # intermittency
    inter = intermittency_table(cm, yk, test_series)
    save(inter, "intermittency_by_series.csv")

    # EV vs ICE
    cm["Year"] = cm["Date"].dt.year
    save(powertrain_trend(cm), "powertrain_trend.csv")

    # macro lead and lag
    xc = macro_correlations(cm, macro)
    save(xc, "macro_lag_correlations.csv")
    save(macro_best_lag(xc), "macro_best_lag.csv")

    # launch curves
    launch_curves, last_cust = launch_curves_table(cm, sku, yk)
    save(launch_curves, "launch_curves.csv")

    # series profile
    prof = series_profile(cm, yk, inter, last_cust, cold, test, sku)
    io.write_parquet(prof, paths.data_processed / "series_profile.parquet")
    counts["series_profile.parquet"] = len(prof)

    # asserts
    it = pd.read_csv(out / "intermittency_by_series.csv")
    checks.check("asserts: no duplicate series in intermittency table", not it.duplicated(SERIES).any(),
                 int(it.duplicated(SERIES).sum()), 0)
    checks.check("asserts: intermittency table covers every history series", len(it) == len(hist_series),
                 len(it), len(hist_series))
    classes = sorted(set(it["SB_Class"]))
    checks.check("asserts: known SB classes only", set(classes) <= {"smooth", "erratic", "intermittent", "lumpy"},
                 classes, ["erratic", "intermittent", "lumpy", "smooth"])
    sp = pd.read_parquet(paths.data_processed / "series_profile.parquet")
    chk = test_series.merge(sp[SERIES + ["SB_Class"]], on=SERIES, how="left")
    checks.check("asserts: every test series in series_profile", chk["SB_Class"].notna().all(),
                 int(chk["SB_Class"].isna().sum()), 0)
    n_cold = int((chk["SB_Class"] == "no_history").sum())
    checks.check("asserts: 10 no_history test series", n_cold == 10, n_cold, 10)
    mlc = pd.read_csv(out / "macro_lag_correlations.csv")
    checks.check("asserts: macro_lag_correlations has 392 unique rows",
                 len(mlc) == 7 * 8 * 7 and not mlc.duplicated(["Product_Family", "Indicator", "Lag"]).any(), len(mlc), 392)
    corr_cols = ["Corr_Full", "Corr_ExCOVID", "Corr_2021H2_2022", "Corr_2023_2026"]
    checks.check("asserts: no NaN correlations", mlc[corr_cols].notna().all().all(), int(mlc[corr_cols].isna().sum().sum()), 0)
    n_best = len(pd.read_csv(out / "macro_best_lag.csv"))
    checks.check("asserts: macro_best_lag has 56 rows", n_best == 56, n_best, 56)
    key_cols = {"seasonal_index_region.csv": ["Region", "Month", "Index"],
                "seasonal_index_family_region.csv": ["Product_Family", "Region", "Month", "Index"],
                "intermittency_by_series.csv": ["SKU_ID", "Region", "SB_Class", "ADI", "CV2"],
                "powertrain_trend.csv": ["Year", "Product_Family", "Powertrain_Application", "Units"],
                "macro_lag_correlations.csv": ["Product_Family", "Indicator", "Lag"],
                "macro_best_lag.csv": ["Product_Family", "Indicator", "Best_Lag_Full", "Best_Lag_ExCOVID"],
                "launch_curves.csv": ["pair", "months_since_launch"]}
    for f, cols in key_cols.items():
        t = pd.read_csv(out / f)
        checks.check(f"asserts: no NaN in key columns of {f}", t[cols].notna().all().all(), int(t[cols].isna().sum().sum()), 0)
    prof_cols = SERIES + ["SB_Class", "Product_Family"]
    checks.check("asserts: series_profile key columns filled", sp[prof_cols].notna().all().all(),
                 int(sp[prof_cols].isna().sum().sum()), 0)
    n_si = len(pd.read_csv(out / "seasonal_index_region.csv"))
    checks.check("asserts: seasonal_index_region has 72 rows", n_si == 6 * 12, n_si, 72)
    return counts
