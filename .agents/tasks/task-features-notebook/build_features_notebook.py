"""Build notebooks/04_features.ipynb from cell definitions.

Same pattern as the EDA builder: each code cell is preceded by a markdown cell with
**Purpose:** and **Result:**. Result text and the Decision cells live in results.py
(RESULTS dict keyed by cell id) so they can be filled in after a first execution.

Run from workspace root:
.venv/bin/python .agents/tasks/task-features-notebook/build_features_notebook.py
"""
import importlib.util
import os

import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
NB_PATH = os.path.join(ROOT, "notebooks", "04_features.ipynb")

spec = importlib.util.spec_from_file_location("results", os.path.join(HERE, "results.py"))
results_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(results_mod)
RESULTS = results_mod.RESULTS

CELLS = []  # list of (kind, payload)


def md(text):
    CELLS.append(("md", text.strip("\n")))


def code(cell_id, purpose, source, heading=None):
    CELLS.append(("code", (cell_id, purpose.strip(), source.strip("\n"), heading)))


def concl(key):
    md(RESULTS.get(key, "**Decision for 05:** Pending."))


# ---------------------------------------------------------------------------
md(RESULTS.get("title", "# 04 Feature engineering\n\nPending."))

# ---------------------------------------------------------------------------
code("setup", """
Load the libraries and set the folders. Paths are relative to `notebooks/`. `mi` is the month counter used everywhere in this notebook (0 = 2019-01, 93 = 2026-10, the last history month and the test origin, 112 = 2028-05, the last forecast month). `H = 19` is the number of forecast months. The warning filters only silence numpy messages about empty windows (a rolling mean over 12 unknown months is `NaN` by design).
""", r'''
import os
import re
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from numpy.lib.stride_tricks import sliding_window_view

warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="All-NaN slice encountered")
warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")
np.seterr(divide="ignore", invalid="ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 150)
pd.set_option("display.width", 220)
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")

DATA = "../data/processed/"
RAW = "../student_data/"
EDA = "../reports/eda/"
OUT_FEAT = "../reports/features/"
os.makedirs(OUT_FEAT, exist_ok=True)

FIRST_MONTH = pd.Timestamp("2019-01-01")
LAST_MONTH = pd.Timestamp("2026-10-01")
END = pd.Timestamp("2028-05-01")
H = 19
SERIES = ["SKU_ID", "Region"]
KEY = ["Date", "SKU_ID", "Region"]


def month_index(dates):
    return (dates.dt.year - 2019) * 12 + dates.dt.month - 1


def ts_mi(ts):
    return (ts.year - 2019) * 12 + ts.month - 1


LAST_MI, END_MI = ts_mi(LAST_MONTH), ts_mi(END)
M, M_ALL = LAST_MI + 1, END_MI + 1
MONTHS = pd.date_range(FIRST_MONTH, END, freq="MS")
assert (LAST_MI, END_MI, len(MONTHS)) == (93, 112, 113)
print("History months:", M, "| history + forecast months:", M_ALL, "| H =", H)
''', heading="## 1. Setup and load")

code("load", """
Load the 02_cleaning and 03_eda outputs and `test.csv`. `Date` in `test.csv` is a `YYYY-MM` string and is parsed to the first of the month. `macro_best_lag.csv` gives the per-family lead indicator, `launch_curves.csv` the historical successor ramps and `seasonal_index_region.csv` the full-history index used as a reference for the 2026-10 origin.
""", r'''
cm = pd.read_parquet(DATA + "clean_monthly.parquet").sort_values(SERIES + ["Date"]).reset_index(drop=True)
sp = pd.read_parquet(DATA + "series_profile.parquet")
sku = pd.read_parquet(DATA + "sku_master_clean.parquet")
macro = pd.read_parquet(DATA + "macro_clean.parquet").sort_values("Date").reset_index(drop=True)
ev = pd.read_parquet(DATA + "events_clean.parquet")
ev_month = pd.read_parquet(DATA + "events_monthly.parquet")
test = pd.read_csv(RAW + "test.csv")
test["Date"] = pd.to_datetime(test["Date"], format="%Y-%m")
best_lag = pd.read_csv(EDA + "macro_best_lag.csv")
launch_curves = pd.read_csv(EDA + "launch_curves.csv")
si_eda = pd.read_csv(EDA + "seasonal_index_region.csv")

cm["mi"] = month_index(cm["Date"])
test["mi"] = month_index(test["Date"])
macro["mi"] = month_index(macro["Date"])
ev_month["mi"] = month_index(ev_month["Date"])
assert (macro["mi"].to_numpy() == np.arange(M_ALL)).all(), "macro file must cover 2019-01..2028-05 without gaps"
for name, df in [("clean_monthly", cm), ("series_profile", sp), ("sku_master_clean", sku), ("macro_clean", macro),
                 ("events_clean", ev), ("events_monthly", ev_month), ("test", test), ("macro_best_lag", best_lag),
                 ("launch_curves", launch_curves), ("seasonal_index_region", si_eda)]:
    print(f"{name}: {df.shape[0]:,} rows x {df.shape[1]} columns")
print("test months:", test["Date"].min().strftime("%Y-%m"), "to", test["Date"].max().strftime("%Y-%m"),
      "| test series:", test[SERIES].drop_duplicates().shape[0])
''')

# ---------------------------------------------------------------------------
code("targets", """
Build the target and the masks. `y` is `Units_Demand` with the 600 `Likely_Zero_Order` cells set to 0 (03_eda decision); the other unknown cells (Demand_Status unknown_units or missing_row) stay `NaN`. History features are computed on `y_hist`, which also hides the cells that would distort a level: the COVID months 2020-03 to 2020-08 (`Is_COVID`), the THM-044 Latin America one-off order of 2021-03 and, by default, the `Possible_Constraint` cells (Electrical Assemblies chip shortage months whose demand is probably understated). `y_hist_pc` is the uplift variant: same masks, but `Possible_Constraint` cells are kept at `y x 1.28`. On the target side, `w_train` is 1 only for known `y` outside these masks; `w_train_pc` and `y_pc_uplift` are the target side of the uplift variant.
""", r'''
PC_UPLIFT = 1.28
cm["y"] = cm["Units_Demand"]
cm.loc[cm["Likely_Zero_Order"], "y"] = 0.0
known = cm["y"].notna()
hide_base = cm["Is_COVID"] | cm["Is_One_Off_Order"]
hide = hide_base | cm["Possible_Constraint"]
cm["y_hist"] = cm["y"].where(~hide)
cm["y_hist_pc"] = cm["y"].where(~hide_base)
cm.loc[cm["Possible_Constraint"], "y_hist_pc"] = cm.loc[cm["Possible_Constraint"], "y_hist_pc"] * PC_UPLIFT
cm["y_pc_uplift"] = np.where(cm["Possible_Constraint"], cm["y"] * PC_UPLIFT, cm["y"])
cm["w_train"] = (known & ~hide).astype("int8")
cm["w_train_pc"] = (known & ~hide_base).astype("int8")

reasons = {
    "Likely_Zero_Order (set to 0, kept)": cm["Likely_Zero_Order"],
    "unknown y: unknown_units (ERP migration)": ~known & cm["Demand_Status"].eq("unknown_units"),
    "unknown y: missing_row": ~known & cm["Demand_Status"].eq("missing_row"),
    "Is_COVID (2020-03..2020-08)": cm["Is_COVID"],
    "Is_One_Off_Order (THM-044 LatAm 2021-03)": cm["Is_One_Off_Order"],
    "Possible_Constraint (ELA 2021-03..2022-09)": cm["Possible_Constraint"],
}
mask_tab = pd.DataFrame({"cells": {k: int(v.sum()) for k, v in reasons.items()},
                         "of_which_known_y": {k: int((v & known).sum()) for k, v in reasons.items()}})
display(mask_tab)
print(f"Grid cells: {len(cm):,} | known y: {int(known.sum()):,} | known y_hist: {int(cm['y_hist'].notna().sum()):,} "
      f"| known y_hist_pc: {int(cm['y_hist_pc'].notna().sum()):,}")
print(f"w_train = 1: {int(cm['w_train'].sum()):,} cells ({cm['w_train'].mean() * 100:.2f}%) | "
      f"w_train_pc = 1: {int(cm['w_train_pc'].sum()):,} cells")
print(f"Units on Possible_Constraint cells: y {cm.loc[cm['Possible_Constraint'], 'y'].sum():,.0f}, "
      f"uplift variant {cm.loc[cm['Possible_Constraint'], 'y_pc_uplift'].sum():,.0f}")
mm = pd.DataFrame({"unknown y": ~known, "Is_COVID": cm["Is_COVID"] & known, "Is_One_Off_Order": cm["Is_One_Off_Order"],
                   "Possible_Constraint": cm["Possible_Constraint"] & known}).groupby(cm["Date"]).sum()
fig, ax = plt.subplots(figsize=(14, 3.8))
mm.plot.area(ax=ax, linewidth=0, alpha=0.8)
ax.set_ylabel("Cells hidden from history features")
ax.set_title("Cells with w_train = 0 per month, by reason")
plt.show()
print("Grid cells per month: min", int(cm.groupby("Date").size().min()), "max", int(cm.groupby("Date").size().max()))
''', heading="## 2. Target and masks")
concl("concl_masks")

# ---------------------------------------------------------------------------
code("design", """
Choose how the 19 forecast months are produced. Three designs were compared. **Recursive:** one model predicts one month ahead, and its prediction is fed back as a lag 19 times; errors compound, and every lag feature in the test window is a forecast rather than data. **Lags of 19 months or more only:** one model for all horizons, but it throws away the last 18 months, which hold the current level after customer switches, dormancy and the Helios India step. **Direct (chosen):** every row is (origin, series, target month); all history features are frozen at the origin, and the row carries the horizon `h` plus features of the target month (calendar, events, macro, lifecycle) that are known or planned in advance. In this notebook `lag_k` always means *k months before the origin*, so every feature exists for every `h`. Training and backtest origins are the quarter ends 2021-06 to 2026-09 (22 origins); targets run from O+1 to O+19, cut at 2026-10. The test origin is 2026-10 with targets 2026-11 to 2028-05. The table lists the origins with their rows (grid cells in the target window).
""", r'''
ORIGINS = list(range(ts_mi(pd.Timestamp("2021-06-01")), LAST_MI, 3))
TEST_ORIGIN = LAST_MI
BACKTEST = [ts_mi(pd.Timestamp(d)) for d in ["2023-03-01", "2023-09-01", "2024-03-01"]]
HOLDOUT = ts_mi(pd.Timestamp("2025-03-01"))
assert len(ORIGINS) == 22 and MONTHS[ORIGINS[-1]] == pd.Timestamp("2026-09-01")
assert set(BACKTEST + [HOLDOUT]) <= set(ORIGINS)
cells_per_month = cm.groupby("mi").size()
rows = []
for o in ORIGINS + [TEST_ORIGIN]:
    hmax = min(H, LAST_MI - o) if o != TEST_ORIGIN else H
    role = "test" if o == TEST_ORIGIN else "backtest" if o in BACKTEST else "holdout" if o == HOLDOUT else "train"
    n = len(test) if o == TEST_ORIGIN else int(cells_per_month.loc[o + 1:o + hmax].sum())
    rows.append({"Origin": MONTHS[o].strftime("%Y-%m"), "mi": o, "first_target": MONTHS[o + 1].strftime("%Y-%m"),
                 "last_target": MONTHS[o + hmax].strftime("%Y-%m"), "horizons": hmax, "rows": n, "role": role})
origin_tab = pd.DataFrame(rows)
display(origin_tab)
print("Training rows (all 22 origins):", f"{origin_tab.loc[origin_tab['role'] != 'test', 'rows'].sum():,}",
      "| origins with all 19 horizons:", int((origin_tab["horizons"] == 19).sum() - 1))
''', heading="## 3. Forecast design")
concl("concl_design")

# ---------------------------------------------------------------------------
code("matrices", """
Put the history in numpy matrices with one row per series and one column per month (2019-01 to 2026-10), so that every feature at an origin `o` is a vectorised operation on the columns `<= o`. The series universe is the 3,083 history series plus the 10 cold-start test series from `series_profile`. Cells outside a series' grid (before its first month or after its last) are `NaN`, and `G` marks the grid cells. Static attributes come from `sku_master_clean`; the customer is tracked month by month (`cust_mat`, forward filled), so a feature at origin `o` uses the customer known at `o`. Cold-start series take customer and channel from `test.csv`.
""", r'''
univ = sp[SERIES + ["Has_History", "First_Date"]].sort_values(SERIES).reset_index(drop=True)
univ = univ.merge(sku[["SKU_ID", "Product_Family", "Business_Unit", "Size_Class", "Powertrain_Application",
                       "Launch_Date", "EOL_Date", "Replaces_SKU"]], on="SKU_ID", how="left", validate="many_to_one")
NS = len(univ)
univ["sidx"] = np.arange(NS)
cm = cm.merge(univ[SERIES + ["sidx"]], on=SERIES, how="left", validate="many_to_one")
assert cm["sidx"].notna().all()
r_, c_ = cm["sidx"].to_numpy(), cm["mi"].to_numpy()


def to_mat(col):
    A = np.full((NS, M), np.nan)
    A[r_, c_] = cm[col].to_numpy(dtype=float)
    return A


Yt, Yh, Yh_pc = to_mat("y"), to_mat("y_hist"), to_mat("y_hist_pc")
G = np.zeros((NS, M), bool); G[r_, c_] = True
PCm = np.zeros((NS, M), bool); PCm[r_, c_] = cm["Possible_Constraint"].to_numpy()
Wm = np.zeros((NS, M), np.int8); Wm[r_, c_] = cm["w_train"].to_numpy()
Wpcm = np.zeros((NS, M), np.int8); Wpcm[r_, c_] = cm["w_train_pc"].to_numpy()


def codes(values, cats):
    return pd.Categorical(values, categories=cats).codes.astype(np.int16)


CATS = {
    "SKU_ID": sorted(univ["SKU_ID"].unique()), "Region": sorted(univ["Region"].unique()),
    "Product_Family": sorted(univ["Product_Family"].unique()), "Business_Unit": sorted(univ["Business_Unit"].unique()),
    "Size_Class": sorted(univ["Size_Class"].unique()), "Powertrain_Application": sorted(univ["Powertrain_Application"].unique()),
    "Customer_Name": sorted(set(cm["Customer_Name"]) | set(test["Customer_Name"])),
    "Sales_Channel": sorted(set(cm["Sales_Channel"]) | set(test["Sales_Channel"])),
    "SB_Class_24": ["smooth", "erratic", "intermittent", "lumpy", "too_few_orders", "no_history"],
}
STATIC = {c: codes(univ[c], CATS[c]) for c in ["SKU_ID", "Region", "Product_Family", "Business_Unit", "Size_Class",
                                               "Powertrain_Application"]}
reg_id, fam_id = STATIC["Region"].astype(int), STATIC["Product_Family"].astype(int)
NREG, NFAM = len(CATS["Region"]), len(CATS["Product_Family"])
fr_id = fam_id * NREG + reg_id

# customer per month (forward filled), cold-start series from test.csv
cust_codes = np.full((NS, M), np.nan)
cust_codes[r_, c_] = codes(cm["Customer_Name"], CATS["Customer_Name"])
tfirst = test.groupby(SERIES)[["Customer_Name", "Sales_Channel"]].first().reset_index()
cold_idx = univ.loc[~univ["Has_History"], SERIES].merge(univ[SERIES + ["sidx"]]).merge(tfirst, on=SERIES)
cust_codes[cold_idx["sidx"].to_numpy(), :] = codes(cold_idx["Customer_Name"], CATS["Customer_Name"])[:, None]
cust_mat = pd.DataFrame(cust_codes).ffill(axis=1).bfill(axis=1).to_numpy().astype(np.int16)
assert cm.groupby("sidx")["Sales_Channel"].nunique().max() == 1, "a channel changes inside a series"
chan = cm.groupby("sidx")["Sales_Channel"].last()
chan_ser = pd.Series(index=np.arange(NS), dtype=object)
chan_ser.loc[chan.index] = chan.to_numpy()
chan_ser.loc[cold_idx["sidx"].to_numpy()] = cold_idx["Sales_Channel"].to_numpy()
chan_id = codes(chan_ser.to_numpy(), CATS["Sales_Channel"]).astype(int)
STATIC["Sales_Channel"] = chan_id.astype(np.int16)
assert (chan_id >= 0).all() and (cust_mat >= 0).all()


def date_mi(s):
    return np.where(s.notna(), (s.dt.year - 2019) * 12 + s.dt.month - 1, np.nan)


launch_mi, eol_mi, first_mi = date_mi(univ["Launch_Date"]), date_mi(univ["EOL_Date"]), date_mi(univ["First_Date"])
sku_code = STATIC["SKU_ID"].astype(int)
NSKU = len(CATS["SKU_ID"])
print(f"Series: {NS:,} ({int(univ['Has_History'].sum()):,} with history, {int((~univ['Has_History']).sum())} cold start) "
      f"| matrices {Yt.shape} | grid cells {int(G.sum()):,} | known y {int((~np.isnan(Yt)).sum()):,} "
      f"| known y_hist {int((~np.isnan(Yh)).sum()):,}")
print("Grid months per series: min", int(G.sum(1)[univ['Has_History'].to_numpy()].min()), "max", int(G.sum(1).max()),
      "| series starting after 2019-01:", int((G.argmax(1)[univ['Has_History'].to_numpy()] > 0).sum()),
      "| series ending before 2026-10:", int((~G[:, -1] & univ['Has_History'].to_numpy()).sum()))
print("Memory of the five float matrices: %.1f MB" % ((Yt.nbytes * 3 + G.nbytes + PCm.nbytes) / 1e6))
''', heading="## 4. Series matrix")

# ---------------------------------------------------------------------------
code("customer_switch", """
Detect customer switches: months where a series' `Customer_Name` differs from the previous month. 03_eda found 23 series with one switch each. For these series the level features below (lags, rolling statistics, EWMA, same-month values) only use months from the switch onwards once the switch lies at or before the origin, because the old customer's volume is a poor guide (level changes of -48% to +115%).
""", r'''
cs = cm[["sidx", "mi", "Customer_Name"]].copy()
cs["prev"] = cs.groupby("sidx")["Customer_Name"].shift(1)
sw = cs[cs["prev"].notna() & (cs["Customer_Name"] != cs["prev"])]
last_sw = sw.groupby("sidx")["mi"].max()
switch_mi = np.full(NS, np.nan)
switch_mi[last_sw.index.to_numpy()] = last_sw.to_numpy()
print("Series with a customer switch:", len(last_sw), "| switches per series:", sw.groupby("sidx").size().value_counts().to_dict(),
      "| first and last switch month:", MONTHS[int(last_sw.min())].strftime("%Y-%m"), MONTHS[int(last_sw.max())].strftime("%Y-%m"))
print("Switch months per year:", pd.Series(MONTHS[last_sw.to_numpy()].year).value_counts().sort_index().to_dict())
''', heading="## 5. History features at the origin")

code("hist_features", """
`hist_features(Y, o)` computes every demand-history feature for all series at origin `o`, reading only `Y[:, :o+1]`. Level features: `lag_0` (the origin month), `lag_1`, `lag_2`, `lag_5`, `lag_11` (months before the origin), rolling means over 3, 6, 12 and 24 months, medians over 6 and 12, std and max over 12, `n_known_12` (known months behind `roll_mean_12`), `nz_mean_12` (mean order size), `ewma_03` (exponential level with alpha 0.3 over known months), `momentum_3_12` (3 over 12-month mean) and `yoy_12` (last 12 over the previous 12 months). For the 23 switched series all of these level columns, including `n_known_12`, use post-switch months only once the switch is at or before the origin. Intermittency on the 24 months before the origin, from the first order month in that window: `zero_share_24`, `ADI_24`, `CV2_24`, `SB_Class_24` (ADI 1.32, CV2 0.49; `too_few_orders` for series with history but fewer than 2 order months in the window, `no_history` for series without any known month up to the origin) and `Order_Cycle_24` (modal gap between order months, 1 to 12). On the full history to `o` (pre-switch months included, because the order cycle usually survives a customer change): `months_since_last_order`, `dormant` (6 months or more), `Total_Demand`, `Last12_Demand`, `series_age` and `has_history`. The demo runs it at the 2026-10 origin and compares the classes with the full-history classes of 03_eda.
""", r'''
def nz_div(a, b):
    return np.where((b > 0) & np.isfinite(b), a / b, np.nan)


def hist_features(Y, o):
    Yo = Y[:, :o + 1]
    cols = np.arange(o + 1)
    Ylev = Yo.copy()
    sw_on = np.nan_to_num(switch_mi, nan=1e9) <= o
    Ylev[sw_on[:, None] & (cols[None, :] < np.nan_to_num(switch_mi, nan=0)[:, None])] = np.nan
    win = lambda A, k: A[:, max(0, o - k + 1):o + 1]
    f = {}
    for k in [0, 1, 2, 5, 11]:
        f[f"lag_{k}"] = Ylev[:, o - k]
    for k in [3, 6, 12, 24]:
        f[f"roll_mean_{k}"] = np.nanmean(win(Ylev, k), 1)
    f["roll_median_6"] = np.nanmedian(win(Ylev, 6), 1)
    f["roll_median_12"] = np.nanmedian(win(Ylev, 12), 1)
    f["roll_std_12"] = np.nanstd(win(Ylev, 12), 1)
    f["roll_max_12"] = np.nanmax(win(Ylev, 12), 1)
    f["n_known_12"] = (~np.isnan(win(Ylev, 12))).sum(1).astype(float)
    w12 = win(Ylev, 12)
    f["nz_mean_12"] = np.nanmean(np.where(w12 > 0, w12, np.nan), 1)
    lvl = np.full(NS, np.nan)
    for m in range(o + 1):
        x = Ylev[:, m]
        k = ~np.isnan(x)
        lvl = np.where(k & np.isnan(lvl), x, np.where(k, 0.3 * x + 0.7 * lvl, lvl))
    f["ewma_03"] = lvl
    f["momentum_3_12"] = nz_div(f["roll_mean_3"], f["roll_mean_12"])
    f["yoy_12"] = nz_div(f["roll_mean_12"], np.nanmean(Ylev[:, o - 23:o - 11], 1))
    # intermittency on the last 24 months, from the first order month in the window
    W = Yo[:, o - 23:o + 1]
    kn, pos = ~np.isnan(W), np.nan_to_num(W) > 0
    c24 = np.arange(24)
    any_pos = pos.any(1)
    fp = np.where(any_pos, pos.argmax(1), 24)
    valid = kn & (c24[None, :] >= fp[:, None])
    n, nz = valid.sum(1), pos.sum(1)
    f["zero_share_24"] = np.where(n > 0, 1 - nz / np.maximum(n, 1), np.where(kn.any(1), 1.0, np.nan))
    f["ADI_24"] = nz_div(n.astype(float), nz.astype(float))
    pv = np.where(pos, W, np.nan)
    f["CV2_24"] = (np.nanstd(pv, 1) / np.nanmean(pv, 1)) ** 2
    adi, cv2 = f["ADI_24"], f["CV2_24"]
    ever_known = (~np.isnan(Yo)).any(1)
    sb = np.select([~ever_known, nz < 2, (adi < 1.32) & (cv2 < 0.49), adi < 1.32, cv2 < 0.49], [5, 4, 0, 1, 2], 3)
    f["SB_Class_24"] = sb
    pidx = np.where(pos, c24[None, :], -1)
    prevp = np.concatenate([np.full((NS, 1), -1), np.maximum.accumulate(pidx, 1)[:, :-1]], 1)
    gap = np.where(pos & (prevp >= 0), c24[None, :] - prevp, 0)
    cnt = np.zeros((NS, 25))
    rr, cc = np.nonzero(gap)
    np.add.at(cnt, (rr, gap[rr, cc]), 1)
    f["Order_Cycle_24"] = np.where(nz >= 2, np.clip(cnt[:, 1:].argmax(1) + 1, 1, 12), np.nan)
    # full history to the origin
    posf = np.nan_to_num(Yo) > 0
    last = np.where(posf.any(1), o - posf[:, ::-1].argmax(1), np.nan)
    f["last_order_mi"] = last
    f["months_since_last_order"] = o - last
    f["dormant"] = (np.nan_to_num(f["months_since_last_order"], nan=-1) >= 6).astype(float)
    knf = ~np.isnan(Yo)
    has = knf.any(1)
    f["has_history"] = has.astype(float)
    f["Total_Demand"] = np.where(has, np.nansum(Yo, 1), np.nan)
    f["Last12_Demand"] = np.where(has, np.nansum(win(Yo, 12), 1), np.nan)
    f["series_age"] = np.where(has, o - knf.argmax(1), np.nan)
    f["Ylev"] = Ylev
    return f


hf93 = hist_features(Yh, TEST_ORIGIN)
hist = univ["Has_History"].to_numpy()
demo = pd.DataFrame({k: v for k, v in hf93.items() if k != "Ylev"})[hist]
display(demo[["lag_0", "roll_mean_3", "roll_mean_12", "roll_mean_24", "ewma_03", "nz_mean_12", "momentum_3_12", "yoy_12",
              "zero_share_24", "ADI_24", "CV2_24", "Order_Cycle_24", "months_since_last_order"]].describe().T.round(3))
sb93 = pd.Series(np.array(CATS["SB_Class_24"])[hf93["SB_Class_24"]], name="SB_Class_24")[hist].reset_index(drop=True)
eda_cls = univ.loc[hist, SERIES].merge(sp[SERIES + ["SB_Class"]], on=SERIES)["SB_Class"].reset_index(drop=True)
display(pd.crosstab(eda_cls.rename("SB_Class full history (03_eda)"), sb93, margins=True))
print("Dormant at 2026-10 (no order for 6+ months):", int(demo["dormant"].sum()),
      "| Order_Cycle_24:", pd.Series(hf93["Order_Cycle_24"][hist]).value_counts(dropna=False).sort_index().to_dict())
''')

code("hist_pc_variant", """
Run the same function on `y_hist_pc` (Possible_Constraint cells kept at x1.28) at the 2022-06 origin, whose 24-month lookback covers most of the shortage, and compare the two variants on the Electrical Assemblies series. The windowed columns (rolling means, lags, intermittency) differ only while the lookback touches 2021-03 to 2022-09, but the full-history columns (`Total_Demand`, `series_age`, `ewma_03`) keep a difference at every later origin, so the uplift table in section 12 covers every origin.
""", r'''
o_demo = ts_mi(pd.Timestamp("2022-06-01"))
ela = (univ["Product_Family"] == "Electrical Assemblies").to_numpy()
a, b = hist_features(Yh, o_demo), hist_features(Yh_pc, o_demo)
cmp_pc = pd.DataFrame({f: {"mask (default)": np.nanmean(a[f][ela]), "x1.28 uplift": np.nanmean(b[f][ela])}
                       for f in ["roll_mean_3", "roll_mean_12", "roll_mean_24", "n_known_12", "ewma_03", "zero_share_24"]}).T
cmp_pc["ratio"] = cmp_pc["x1.28 uplift"] / cmp_pc["mask (default)"]
display(cmp_pc.round(3))
print("ELA series:", int(ela.sum()), "| other families identical:",
      all(np.array_equal(a[f][~ela], b[f][~ela], equal_nan=True) for f in ["roll_mean_12", "lag_0", "ewma_03"]))
''')
concl("concl_hist")

code("group_trend", """
Group level and trend features (r5_level), so the model can see whether a whole family x region, family or region is rising or falling at the origin. `group_features(Y, o, hf)` reads only `Y[:, :o+1]` and `G[:, :o+1]` (months `o-23` to `o`). Group monthly totals use the coverage scaling of the seasonal index (section 6): known total x grid cells / known cells, `NaN` when no cell of the group is known (for example the COVID months in `y_hist`). `fr_level_12` is the mean scaled family x region total over the 12 months to the origin; `fr_trend_12_24`, `fam_trend_12_24` and `reg_trend_12_24` divide that 12-month mean by the 24-month mean of the family x region, family and region totals (`NaN` if the 24-month mean is not positive, or if the group has no known month in `o-23` to `o-12`: both means would then cover the same months and read exactly 1.0, which is the case for Middle East & Africa at the 2022 origins after its 2022 entry). `fr_share_12` is the series' `Last12_Demand` over the unscaled family x region sum of the same 12 months (`NaN` without history), and `fr_share_change` divides it by the same share over months `o-23` to `o-12` (`NaN` when the series has no known month there or its share was 0). The function uses the `Y` it is given, so the uplift table recomputes the columns on `y_hist_pc`; `reg_trend_12_24` is left out of that swap (see the export cell). The demo lists the family and region trends at the four fold origins and the test origin, charts the family trend over all origins, and checks whether a trend persists: for every family x region at the 16 origins with all 19 horizons, the realised ratio is the scaled mean monthly `y_hist` total of the 19 target months over `fr_level_12`. This check reads target months and is a diagnostic only; the features never do.
""", r'''
GT_IDS = {"fr": (fr_id, NFAM * NREG), "fam": (fam_id, NFAM), "reg": (reg_id, NREG)}
GT_H = {g: np.eye(n)[ids].T for g, (ids, n) in GT_IDS.items()}


def group_totals(Y, Hg, a, b):
    """Coverage-scaled monthly totals per group for months a..b (group x month)."""
    Ys, Gs = Y[:, a:b + 1], G[:, a:b + 1]
    kn = ~np.isnan(Ys) & Gs
    tot, cells, known_ = Hg @ np.where(kn, Ys, 0.0), Hg @ Gs, Hg @ kn
    return np.where(known_ > 0, tot * cells / np.maximum(known_, 1), np.nan)


def group_features(Y, o, hf):
    f = {}
    for g, (ids, _) in GT_IDS.items():
        ys = group_totals(Y, GT_H[g], o - 23, o)
        m12, m24 = np.nanmean(ys[:, 12:], 1), np.nanmean(ys, 1)
        if g == "fr":
            f["fr_level_12"] = m12[ids]
        # a group with no known month in o-23..o-12 has m12 == m24, which would read as a flat 1.0
        old_known = np.isfinite(ys[:, :12]).any(1)
        f[f"{g}_trend_12_24"] = np.where(old_known, nz_div(m12, m24), np.nan)[ids]
    W = Y[:, o - 23:o + 1]
    s_prev = np.where((~np.isnan(W[:, :12])).any(1), np.nansum(W[:, :12], 1), np.nan)
    g12 = np.bincount(fr_id, weights=np.nansum(W[:, 12:], 1), minlength=NFAM * NREG)[fr_id]
    g_prev = np.bincount(fr_id, weights=np.nan_to_num(s_prev), minlength=NFAM * NREG)[fr_id]
    share = np.where((hf["has_history"] > 0) & (g12 > 0), hf["Last12_Demand"] / g12, np.nan)
    share_prev = np.where(np.isfinite(s_prev) & (g_prev > 0), s_prev / g_prev, np.nan)
    f["fr_share_12"] = share
    f["fr_share_change"] = nz_div(share, share_prev)
    return f


GT_COLS = ["fr_level_12", "fr_trend_12_24", "fam_trend_12_24", "reg_trend_12_24", "fr_share_12", "fr_share_change"]
lab = lambda o: MONTHS[o].strftime("%Y-%m")
gf = {o: group_features(Yh, o, hist_features(Yh, o)) for o in ORIGINS + [TEST_ORIGIN]}
assert all(list(v) == GT_COLS for v in gf.values())
per_group = lambda x, ids, names: pd.Series(x).groupby(ids).first().set_axis(names)
fam_tr = pd.DataFrame({lab(o): per_group(gf[o]["fam_trend_12_24"], fam_id, CATS["Product_Family"]) for o in gf})
reg_tr = pd.DataFrame({lab(o): per_group(gf[o]["reg_trend_12_24"], reg_id, CATS["Region"]) for o in gf})
demo_o = [lab(o) for o in BACKTEST + [HOLDOUT, TEST_ORIGIN]]
display(pd.concat({"fam_trend_12_24": fam_tr[demo_o], "reg_trend_12_24": reg_tr[demo_o]}).round(3))
fig, ax = plt.subplots(figsize=(13, 4.5))
fam_tr.T.set_axis(MONTHS[list(gf)]).plot(ax=ax, marker="o", ms=3)
ax.axhline(1, color="grey", lw=0.6)
ax.set_xlabel("Forecast origin")
ax.set_ylabel("12-month mean / 24-month mean")
ax.set_title("fam_trend_12_24 per family at each origin (only data up to the origin)")
ax.legend(fontsize=7, ncol=2)
plt.show()
# persistence check (diagnostic, reads the target months)
pers = []
for o in ORIGINS:
    if o + H > LAST_MI:
        continue
    g = pd.DataFrame({"fr": fr_id, "trend": gf[o]["fr_trend_12_24"], "level": gf[o]["fr_level_12"]}).groupby("fr").first()
    fut = np.nanmean(group_totals(Yh, GT_H["fr"], o + 1, o + H), 1)
    g["realised"] = nz_div(fut[g.index.to_numpy()], g["level"].to_numpy())
    pers.append(g.assign(Origin=lab(o)))
pers = pd.concat(pers).dropna(subset=["trend", "realised"])
bins = pd.cut(pers["trend"], [-np.inf, 0.95, 1.05, np.inf], labels=["below 0.95", "0.95 to 1.05", "above 1.05"])
print(f"Persistence check: {len(pers):,} (family x region, origin) pairs at {pers['Origin'].nunique()} origins | Pearson correlation "
      f"of fr_trend_12_24 with the realised ratio: {pers['trend'].corr(pers['realised']):.3f}")
display(pers.groupby(bins, observed=False).agg(groups=("realised", "size"), mean_trend=("trend", "mean"),
                                               mean_realised=("realised", "mean"), median_realised=("realised", "median")).round(3))
f93 = gf[TEST_ORIGIN]
ok_s = np.isfinite(f93["fr_share_12"])
assert np.allclose(np.bincount(fr_id[ok_s], weights=f93["fr_share_12"][ok_s])[np.unique(fr_id[ok_s])], 1.0)
display(pd.DataFrame({c: f93[c][hist] for c in GT_COLS}).describe().T.round(3))
print("At 2026-10, history series: fr_share_12 sums to 1 within every family x region; NaN counts:",
      {c: int(np.isnan(f93[c][hist]).sum()) for c in GT_COLS})
''')
concl("concl_group_trend")

# ---------------------------------------------------------------------------
code("seasonal", """
Seasonal indices recomputed at each origin with the 03_eda method: coverage-scaled group totals of `y` divided by a centred 2x12 moving average (weights W13), averaged per calendar month, normalised to mean 1. A centred average at month `m` needs data up to `m + 6`, so at origin `o` only ratio months `m <= o - 6` are used. As in 03_eda, ratio months whose 13-month window touches the COVID months 2020-03 to 2020-08 (2019-09 to 2021-02) and the pre-buy months 2022-11 to 2023-01 are left out, which leaves 2019-07, 2019-08 and 2021-03 onwards. Calendar months without any ratio get 1.0. The family x region index is shrunk toward the region index with weight `n / (n + 2)`, where `n` is the number of years behind that month (`N_Years`). The chart follows two key months per origin, and the last table compares the 2026-10 origin with `reports/eda/seasonal_index_region.csv`.
""", r'''
W13 = np.r_[0.5, np.ones(11), 0.5] / 12
K_SHRINK = 2
EXCL_RATIO = set(range(ts_mi(pd.Timestamp("2019-09-01")), ts_mi(pd.Timestamp("2021-02-01")) + 1)) | \
    {ts_mi(pd.Timestamp(d)) for d in ["2022-11-01", "2022-12-01", "2023-01-01"]}
H_REG = np.eye(NREG)[reg_id].T
H_FR = np.eye(NFAM * NREG)[fr_id].T


def ratio_index(Yt_, o, Hg):
    Ys, Gs = Yt_[:, :o + 1], G[:, :o + 1]
    kn = ~np.isnan(Ys) & Gs
    tot, cells, known_ = Hg @ np.where(kn, Ys, 0.0), Hg @ Gs, Hg @ kn
    ys = np.where(known_ > 0, tot * cells / np.maximum(known_, 1), np.nan)
    ratio = np.full(ys.shape, np.nan)
    if o + 1 >= 13:
        ma = sliding_window_view(ys, 13, axis=1) @ W13
        ratio[:, 6:o - 5] = np.where(ma > 0, ys[:, 6:o - 5] / ma, np.nan)
    ok = np.array([(6 <= m <= o - 6) and (m not in EXCL_RATIO) for m in range(o + 1)])
    ratio[:, ~ok] = np.nan
    cal = np.arange(o + 1) % 12
    idx = np.stack([np.nanmean(ratio[:, cal == c], 1) for c in range(12)], 1)
    n = np.stack([np.isfinite(ratio[:, cal == c]).sum(1) for c in range(12)], 1)
    return idx, n


def seasonal_at(Yt_, o):
    ri_, nr = ratio_index(Yt_, o, H_REG)
    ri_ = np.where(np.isfinite(ri_), ri_, 1.0)
    SIR = ri_ / ri_.mean(1, keepdims=True)
    fi, nf = ratio_index(Yt_, o, H_FR)
    reg_of = np.arange(NFAM * NREG) % NREG
    fi = np.where(np.isfinite(fi), fi, 0.0)
    SIF = (nf * fi + K_SHRINK * SIR[reg_of]) / (nf + K_SHRINK)
    SIF = SIF / SIF.mean(1, keepdims=True)
    return SIR, SIF, nr, nf


SI = {o: seasonal_at(Yt, o) for o in ORIGINS + [TEST_ORIGIN]}
ri_eu, ri_na, ri_ap = [CATS["Region"].index(r) for r in ["Europe", "North America", "Asia Pacific"]]
stab = pd.DataFrame({"Europe August": [SI[o][0][ri_eu, 7] for o in SI], "North America July": [SI[o][0][ri_na, 6] for o in SI],
                     "Asia Pacific February": [SI[o][0][ri_ap, 1] for o in SI],
                     "years behind Europe August": [SI[o][2][ri_eu, 7] for o in SI]},
                    index=[MONTHS[o] for o in SI])
fig, ax = plt.subplots(figsize=(13, 4))
stab[["Europe August", "North America July", "Asia Pacific February"]].plot(ax=ax, marker="o")
ax.axhline(1, color="grey", lw=0.6)
ax.set_ylabel("Region seasonal index")
ax.set_xlabel("Forecast origin")
ax.set_title("Key seasonal indices recomputed at each origin (only data before the origin)")
plt.show()
display(stab.iloc[[0, 1, 2, 4, 8, 12, 16, 21, 22]].round(3))
SIR93 = SI[TEST_ORIGIN][0]
cmp_si = si_eda.copy()
cmp_si["Index_04"] = [SIR93[CATS["Region"].index(r), m - 1] for r, m in zip(cmp_si["Region"], cmp_si["Month"])]
cmp_si["diff"] = cmp_si["Index_04"] - cmp_si["Index"]
print("2026-10 origin vs reports/eda/seasonal_index_region.csv: max |difference| %.4f (at %s month %d), mean |difference| %.4f"
      % (cmp_si["diff"].abs().max(), *cmp_si.loc[cmp_si["diff"].abs().idxmax(), ["Region", "Month"]], cmp_si["diff"].abs().mean()))
display(cmp_si.pivot(index="Region", columns="Month", values="diff").round(3))
''', heading="## 6. Seasonal features recomputed at each origin")
concl("concl_season")

# ---------------------------------------------------------------------------
code("events", """
Target-month event features, built as arrays over the 113 months (2019-01 to 2028-05) and keyed by scope. Region holidays use `Share_Of_Month_Active` from `events_monthly`: `ramadan_share` (Middle East & Africa only), `lny_share` (Asia Pacific only), and the flags `na_retooling` (North America July) and `eu_shutdown` (Europe August). Customer events need customer and region: `orion_na_shutdown` (EV-062), `helios_india_line2` (EV-052), `nexon_strike` (EV-038); `red_sea_export` (EV-039) needs channel Export and region Europe or Middle East & Africa. `prebuy` (2022-11, 2022-12), `post_prebuy_dip` (2023-01), `price_change_pct` (parsed from the 'about X% effective 1 January' price-change descriptions, in January only), `price_announce_large` (EV-030 announcement month) and `months_since_region_entry` (Middle East & Africa from EV-024, other regions from 2019-01). The table lists the forecast-window months with the value of each feature where it is active.
""", r'''
ev_month["Description"] = ev_month["Event_ID"].map(ev.set_index("Event_ID")["Description"])


def share_by_month(mask):
    a = np.zeros(M_ALL)
    s = ev_month[mask & (ev_month["mi"] < M_ALL)]
    np.add.at(a, s["mi"].to_numpy(), s["Share_Of_Month_Active"].to_numpy())
    return a


hol = ev_month["Event_Type"] == "Holiday"
RAMADAN = share_by_month(hol & ev_month["Description"].str.contains("Ramadan"))
LNY = share_by_month(hol & ev_month["Description"].str.contains("Lunar New Year"))
NA_RET = (share_by_month(hol & (ev_month["Scope_Region"] == "North America")) > 0).astype(float)
EU_SHUT = (share_by_month(hol & (ev_month["Scope_Region"] == "Europe")) > 0).astype(float)


def scoped(eid):
    e = ev_month[ev_month["Event_ID"] == eid]
    a = np.zeros(M_ALL)
    a[e["mi"][e["mi"] < M_ALL].to_numpy()] = 1.0
    return a, e["Scope_Customer"].iloc[0], e["Scope_Region"].iloc[0]


CUST_EVENTS = {"orion_na_shutdown": scoped("EV-062"), "helios_india_line2": scoped("EV-052"), "nexon_strike": scoped("EV-038")}
RED_SEA = scoped("EV-039")[0]
RED_SEA_REGIONS = [CATS["Region"].index(r) for r in ["Europe", "Middle East & Africa"]]
EXPORT = CATS["Sales_Channel"].index("Export")
PRICE = np.zeros(M_ALL)
pr = ev[ev["Event_Type"] == "Price Change"].copy()
pr["pct"] = pr["Description"].str.extract(r"about ([\d.]+)% effective 1 January")[0].astype(float)
for r in pr.dropna(subset=["pct"]).itertuples():
    PRICE[ts_mi(r.Start_Date)] = r.pct
ANNOUNCE = np.zeros(M_ALL)
ANNOUNCE[[ts_mi(d) for d in ev.loc[ev["Event_Type"] == "Announcement", "Start_Date"]]] = 1.0
PREBUY, DIP = np.zeros(M_ALL), np.zeros(M_ALL)
PREBUY[[ts_mi(pd.Timestamp("2022-11-01")), ts_mi(pd.Timestamp("2022-12-01"))]] = 1.0
DIP[ts_mi(pd.Timestamp("2023-01-01"))] = 1.0
ENTRY = np.zeros(NREG)
ENTRY[CATS["Region"].index("Middle East & Africa")] = ts_mi(ev.loc[ev["Event_ID"] == "EV-024", "Start_Date"].iloc[0])
MEA, APAC, NA, EU = [CATS["Region"].index(r) for r in ["Middle East & Africa", "Asia Pacific", "North America", "Europe"]]


def event_features(ri, ti, cust):
    reg = reg_id[ri]
    d = {"ramadan_share": RAMADAN[ti] * (reg == MEA), "lny_share": LNY[ti] * (reg == APAC),
         "na_retooling": NA_RET[ti] * (reg == NA), "eu_shutdown": EU_SHUT[ti] * (reg == EU)}
    for name, (arr, c, r) in CUST_EVENTS.items():
        d[name] = arr[ti] * (cust == CATS["Customer_Name"].index(c)) * (reg == CATS["Region"].index(r))
    d["red_sea_export"] = RED_SEA[ti] * (chan_id[ri] == EXPORT) * np.isin(reg, RED_SEA_REGIONS)
    d["prebuy"], d["post_prebuy_dip"] = PREBUY[ti], DIP[ti]
    d["price_change_pct"], d["price_announce_large"] = PRICE[ti], ANNOUNCE[ti]
    d["months_since_region_entry"] = ti - ENTRY[reg]
    return d


win_m = np.arange(LAST_MI + 1, M_ALL)
evt = pd.DataFrame({"ramadan_share (MEA)": RAMADAN[win_m], "lny_share (APAC)": LNY[win_m], "na_retooling (NA)": NA_RET[win_m],
                    "eu_shutdown (EU)": EU_SHUT[win_m], **{f"{k} ({v[1]})": v[0][win_m] for k, v in CUST_EVENTS.items()},
                    "red_sea_export": RED_SEA[win_m], "prebuy": PREBUY[win_m], "post_prebuy_dip": DIP[win_m],
                    "price_change_pct": PRICE[win_m], "price_announce_large": ANNOUNCE[win_m]},
                   index=MONTHS[win_m].strftime("%Y-%m"))
display(evt.loc[(evt != 0).any(axis=1), (evt != 0).any(axis=0)].round(2))
print("Columns that are 0 in the whole forecast window:", [c for c in evt.columns if (evt[c] == 0).all()])
c93 = cust_mat[:, TEST_ORIGIN]
for name, (arr, c, r) in CUST_EVENTS.items():
    n = int(((c93 == CATS["Customer_Name"].index(c)) & (reg_id == CATS["Region"].index(r))).sum())
    print(f"{name}: scope {c} | {r}, {n} series at the 2026-10 origin, active months in history {int(arr[:M].sum())}, in window {int(arr[M:].sum())}")
print("Price change % by January:", {int(MONTHS[m].year): float(PRICE[m]) for m in np.nonzero(PRICE)[0]})
''', heading="## 7. Target-month features: calendar and events")
concl("concl_events")

# ---------------------------------------------------------------------------
code("macro", """
Macro features at the target month `t`, using the 03_eda definition: indicators as 12-month differences, `Auto_Production_YoY_Pct` as it is. The file covers 2019-01 to 2028-05, so every lag exists for every target month. Features: PMI, new vehicle orders and auto production at lags 2 and 3 (value at `t-2` and `t-3`), industrial utilisation at lags 0, 1 and 2, the EV adoption level and its 12-month change at `t`. The per-family lead is the surviving pair from `macro_best_lag.csv` with `Best_Lag_ExCOVID >= 1` and the largest `|Corr_ExCOVID|`; `family_lead_macro` is that indicator's 12-month change at its lag, `family_lead_sign` the sign of the correlation.
""", r'''
mx = macro.set_index("mi")
D12 = mx.drop(columns=["Date", "Year", "Month"]).diff(12)
D12["Auto_Production_YoY_Pct"] = mx["Auto_Production_YoY_Pct"]


def lagged(col, k):
    a = np.full(M_ALL, np.nan)
    a[k:] = D12[col].to_numpy()[:M_ALL - k]
    return a


MACRO = {}
for short, col in [("pmi_d12", "ISM_Manufacturing_PMI"), ("nvo_d12", "New_Vehicle_Orders_Index"), ("autoprod_yoy", "Auto_Production_YoY_Pct")]:
    for k in [2, 3]:
        MACRO[f"{short}_lag{k}"] = lagged(col, k)
for k in [0, 1, 2]:
    MACRO[f"util_d12_lag{k}"] = lagged("Industrial_Util_Rate_Pct", k)
MACRO["ev_index"] = mx["EV_Adoption_Index"].to_numpy()
MACRO["ev_index_d12"] = lagged("EV_Adoption_Index", 0)
lead = best_lag[best_lag["Survives"] & (best_lag["Best_Lag_ExCOVID"] >= 1)].copy()
lead = lead.loc[lead.groupby("Product_Family")["Corr_ExCOVID"].apply(lambda s: s.abs().idxmax())]
LEAD_VAL = np.full((NFAM, M_ALL), np.nan)
LEAD_SIGN = np.zeros(NFAM)
for r in lead.itertuples():
    fi = CATS["Product_Family"].index(r.Product_Family)
    LEAD_VAL[fi] = lagged(r.Indicator, int(r.Best_Lag_ExCOVID))
    LEAD_SIGN[fi] = np.sign(r.Corr_ExCOVID)


def macro_features(ri, ti):
    d = {k: v[ti] for k, v in MACRO.items()}
    d["family_lead_macro"] = LEAD_VAL[fam_id[ri], ti]
    d["family_lead_sign"] = LEAD_SIGN[fam_id[ri]]
    return d


display(lead[["Product_Family", "Indicator", "Best_Lag_ExCOVID", "Corr_ExCOVID", "Corr_2021H2_2022", "Corr_2023_2026"]]
        .set_index("Product_Family").round(3))
print("Families without a lead pair:", sorted(set(CATS["Product_Family"]) - set(lead["Product_Family"])))
mt = pd.DataFrame(MACRO)
rng = pd.DataFrame({"history 2021-07..2026-10 mean": mt.iloc[30:M].mean(), "window 2026-11..2028-05 mean": mt.iloc[M:].mean(),
                    "window min": mt.iloc[M:].min(), "window max": mt.iloc[M:].max(), "NaN in target months 2021-07..2028-05": mt.iloc[30:].isna().sum()})
display(rng.round(2))
''', heading="## 8. Macro features at the target month")
concl("concl_macro")

# ---------------------------------------------------------------------------
code("lifecycle", """
Lifecycle features at the target month and successor / predecessor features. `months_since_launch` counts from `Launch_Date` (from `First_Date` when the launch is before 2019), `months_to_eol` and `after_eol` from `EOL_Date`. `is_successor` / `is_predecessor` come from `Replaces_SKU`. `pred_sku_level` is the predecessor SKU's mean monthly total (all regions) over the 12 months to the origin, `months_since_successor_launch` and `pred_taper` (target between the successor launch and the own EOL) describe the predecessor run-out. `frc_total_12` is the mean monthly demand of the series' family-region-channel group over the 12 months to the origin and `frc_share` the series' share of it. For series without history at the origin, `cold_split_share` splits the SKU total over its series in proportion to their group totals.
""", r'''
H_SKU = np.eye(NSKU)[sku_code].T
pred_code = np.where(univ["Replaces_SKU"].notna(), codes(univ["Replaces_SKU"].fillna("x"), CATS["SKU_ID"]), -1).astype(int)
succ_of = univ.loc[univ["Replaces_SKU"].notna()].groupby("Replaces_SKU")["Launch_Date"].first()
succ_launch_mi = date_mi(univ["SKU_ID"].map(succ_of))
is_pred = univ["SKU_ID"].isin(succ_of.index).to_numpy()
launch_ref = np.where(univ["Launch_Date"] >= FIRST_MONTH, launch_mi, first_mi)
frc_id = pd.factorize(pd.Series(fam_id * 100 + reg_id * 10 + chan_id))[0]


def frc_series(o, hf):
    last12, has = hf["Last12_Demand"], hf["has_history"] > 0
    tot = np.bincount(frc_id, weights=np.nan_to_num(last12))
    frc_total = tot[frc_id] / 12
    share = np.where(has & (tot[frc_id] > 0), last12 / tot[frc_id], np.nan)
    cold_w = np.where(~has, frc_total, 0.0)
    sku_sum = np.bincount(sku_code, weights=cold_w, minlength=NSKU)
    split = np.where(~has, nz_div(frc_total, sku_sum[sku_code]), np.nan)
    return frc_total, share, split


def lifecycle_features(o, ri, ti, Y, hf):
    W12 = Y[:, o - 11:o + 1]
    kn = ~np.isnan(W12)
    sku_month = np.where(H_SKU @ kn > 0, H_SKU @ np.where(kn, W12, 0.0), np.nan)
    sku_level = np.nanmean(sku_month, 1)
    pc = pred_code[ri]
    eol = eol_mi[ri]
    sl = succ_launch_mi[ri]
    frc_total, share, split = frc_series(o, hf)
    return {"months_since_launch": ti - launch_ref[ri], "months_to_eol": eol - ti,
            "after_eol": (ti > np.nan_to_num(eol, nan=1e9)).astype(float), "is_successor": (pc >= 0).astype(float),
            "is_predecessor": is_pred[ri].astype(float), "pred_sku_level": np.where(pc >= 0, sku_level[np.maximum(pc, 0)], np.nan),
            "months_since_successor_launch": ti - sl,
            "pred_taper": ((ti >= np.nan_to_num(sl, nan=1e9)) & (ti <= np.nan_to_num(eol, nan=1e9))).astype(float),
            "frc_total_12": frc_total[ri], "frc_share": share[ri], "cold_split_share": split[ri]}


lc = univ.assign(successor=pred_code >= 0, predecessor=is_pred, has_eol=~np.isnan(eol_mi),
                 launch_after_2019=univ["Launch_Date"] >= FIRST_MONTH)
display(lc.groupby("Has_History")[["successor", "predecessor", "has_eol", "launch_after_2019"]].sum())
tk = test.merge(univ[SERIES + ["sidx"]], on=SERIES)
after = tk["mi"].to_numpy() > np.nan_to_num(eol_mi[tk["sidx"].to_numpy()], nan=1e9)
print("Test rows after the EOL month:", int(after.sum()), "| SKUs:", sorted(tk.loc[after, "SKU_ID"].unique()))
print("Successor -> predecessor pairs:", univ.loc[pred_code >= 0, ["SKU_ID", "Replaces_SKU"]].drop_duplicates().apply(
    lambda r: f"{r.Replaces_SKU}->{r.SKU_ID}", axis=1).tolist())
''', heading="## 9. Lifecycle and cold start")

code("cold_start", """
Cold-start bases for the 3 planned launches at the 2026-10 origin, recomputed with the 03_eda method (planned_launches cell) and its review probe: (1) `base_plain`, the predecessor's mean monthly SKU demand over 2025-11 to 2026-10; (2) `base_taper`, the plain level divided by the historical predecessor ratio (units / launch base, mean over the 6 historical pairs) over the same months relative to launch; (3) `base_family_norm`, the plain level divided by that ratio measured against the family totals (predecessor ratio / family ratio in the same windows). The asserts check the numbers against 03_eda to 0.1. The chart and the second table show the mean ramp from `launch_curves.csv`, and the last table the successor test series with their split shares at the 2026-10 origin.
""", r'''
pairs = sku[sku["Replaces_SKU"].notna()][["SKU_ID", "Replaces_SKU", "Launch_Date"]].rename(columns={"SKU_ID": "succ", "Replaces_SKU": "pred"})
pairs = pairs.merge(sku[["SKU_ID", "EOL_Date", "Product_Family"]].rename(columns={"SKU_ID": "pred", "EOL_Date": "pred_EOL"}), on="pred")
hist_skus = set(cm["SKU_ID"])
hist_pairs = pairs[pairs["succ"].isin(hist_skus)].sort_values("succ")
plan = pairs[~pairs["succ"].isin(hist_skus)].sort_values("succ")
sm_sku = cm[cm["y"].notna()].groupby(["SKU_ID", "Date"])["y"].sum()
fam_tot = cm.groupby(["Product_Family", "Date"])["y"].sum()
pn = launch_curves.assign(r=launch_curves["predecessor_units"] / launch_curves["predecessor_level"])
rows = []
for p in plan.itertuples():
    L = p.Launch_Date
    rel0 = LAST_MI - ts_mi(L)
    a, b = rel0 - 11, rel0
    ratio = pn[pn["months_since_launch"].between(a, b)].groupby("pair")["r"].mean().mean()
    q = sm_sku.loc[p.pred]
    plain = q[q.index >= "2025-11-01"].mean()
    rel = []
    for h_ in hist_pairs.itertuples():
        Lh = h_.Launch_Date
        f = fam_tot.loc[h_.Product_Family]
        base = f[(f.index >= Lh - pd.DateOffset(months=12)) & (f.index < Lh)].mean()
        w = f[(f.index >= Lh + pd.DateOffset(months=a)) & (f.index <= Lh + pd.DateOffset(months=b))].mean()
        g = pn[(pn["pair"] == f"{h_.pred}->{h_.succ}") & pn["months_since_launch"].between(a, b)]
        rel.append(g["r"].mean() / (w / base))
    ts_ = test[test["SKU_ID"] == p.succ]
    rows.append({"successor": p.succ, "predecessor": p.pred, "launch": L.strftime("%Y-%m"), "pred_EOL": p.pred_EOL.strftime("%Y-%m"),
                 "origin_window_vs_launch": f"{a} to {b}", "base_plain": plain, "hist_pred_ratio": ratio, "base_taper": plain / ratio,
                 "family_rel_ratio": np.mean(rel), "base_family_norm": plain / np.mean(rel),
                 "test_series": ts_[SERIES].drop_duplicates().shape[0], "test_rows": len(ts_)})
cold_base = pd.DataFrame(rows)
display(cold_base.set_index("successor").round(3))
exp_plain, exp_taper = [315.1, 314.6, 364.0], [271.7, 284.7, 288.2]
assert list(cold_base["successor"]) == ["PMP-020", "PTC-029", "THM-012"]
assert np.allclose(cold_base["base_plain"], exp_plain, atol=0.1), cold_base["base_plain"].tolist()
assert np.allclose(cold_base["base_taper"], exp_taper, atol=0.1), cold_base["base_taper"].tolist()
assert abs(cold_base.loc[cold_base["successor"] == "THM-012", "base_family_norm"].iloc[0] - 300.6) < 0.1
ramp = launch_curves[launch_curves["months_since_launch"].between(0, 23)].pivot(
    index="months_since_launch", columns="pair", values="normalised")
ramp_mean = ramp.mean(axis=1)
for k, (a, b) in {"ramp_m1_3": (0, 3), "ramp_m4_6": (3, 6), "ramp_m7_12": (6, 12), "ramp_m13_24": (12, 24)}.items():
    cold_base[k] = ramp_mean.iloc[a:b].mean()
cold_base.to_csv(DATA + "cold_start_base.csv", index=False, lineterminator="\n")
print("Mean ramp (successor units / launch base) by months since launch 0..23:")
print(ramp_mean.round(3).to_dict())
fig, ax = plt.subplots(figsize=(12, 4))
ramp.plot(ax=ax, alpha=0.45, lw=1)
ramp_mean.plot(ax=ax, color="black", lw=2.5, label="mean ramp")
ax.axhline(1, color="grey", ls="--", lw=0.8)
ax.set_xlabel("Months since successor launch")
ax.set_ylabel("Units / launch base")
ax.set_title("Launch ramp used for the cold-start series (mean of the 6 historical pairs)")
ax.legend(fontsize=8)
plt.show()
fs = frc_series(TEST_ORIGIN, hf93)
cold_tab = univ.loc[~univ["Has_History"], SERIES + ["Launch_Date"]].copy()
ci = cold_tab.index.to_numpy()
cold_tab["Sales_Channel"] = np.array(CATS["Sales_Channel"])[chan_id[ci]]
cold_tab["Customer_Name"] = np.array(CATS["Customer_Name"])[cust_mat[ci, TEST_ORIGIN]]
cold_tab["frc_total_12"], cold_tab["cold_split_share"] = fs[0][ci], fs[2][ci]
display(cold_tab.round(3))
assert np.allclose(cold_tab.groupby("SKU_ID")["cold_split_share"].sum(), 1.0)
''')
concl("concl_cold")

# ---------------------------------------------------------------------------
code("assemble", """
`build_rows(o, ri, ti, Yh_, Yt_)` assembles one row per (series `ri`, target month `ti`) for origin `o`: history features from `hist_features`, seasonal features from `seasonal_at`, target-month, event, macro and lifecycle features, and the target columns when the target lies in the history. Seasonal rows: `si_region_t` and `si_famreg_t` (target month), `level_si_12 = roll_mean_12 x si_famreg_t`, `level_si_3` (the 3-month mean deseasonalised by the last 3 months' index, times the target index), `y_same_month` (the most recent month with the target's calendar month at or before the origin, `t - 12 x ceil(h/12)`) and `y_same_month_mean2` (mean of that month and the one 12 months earlier). Cycle phase: `months_from_last_order_t = t - last order month` and `phase_on` when that gap is a multiple of `Order_Cycle_24`. Training rows are the grid cells in each origin's target window; the test rows are exactly the rows of `test.csv`, in its order.
""", r'''
HIST_NUM = ["lag_0", "lag_1", "lag_2", "lag_5", "lag_11", "roll_mean_3", "roll_mean_6", "roll_mean_12", "roll_mean_24",
            "roll_median_6", "roll_median_12", "roll_std_12", "roll_max_12", "n_known_12", "nz_mean_12", "ewma_03",
            "momentum_3_12", "yoy_12", "Total_Demand", "Last12_Demand", "series_age", "has_history",
            "zero_share_24", "ADI_24", "CV2_24", "Order_Cycle_24", "months_since_last_order", "dormant"]
INT8 = ["has_history", "dormant", "phase_on", "na_retooling", "eu_shutdown", "orion_na_shutdown", "helios_india_line2",
        "nexon_strike", "red_sea_export", "prebuy", "post_prebuy_dip", "price_announce_large", "after_eol", "is_successor",
        "is_predecessor", "pred_taper", "month", "quarter", "family_lead_sign"]


def build_rows(o, ri, ti, Yh_, Yt_, targets=True):
    hf = hist_features(Yh_, o)
    SIR, SIF, _, _ = SI[o] if Yt_ is Yt and o in SI else seasonal_at(Yt_, o)
    h = ti - o
    cal = ti % 12
    cust = cust_mat[ri, o]
    d = {"Origin": MONTHS[np.full(len(ri), o)], "Date": MONTHS[ti],
         "SKU_ID": pd.Categorical.from_codes(sku_code[ri], CATS["SKU_ID"]),
         "Region": pd.Categorical.from_codes(reg_id[ri], CATS["Region"]), "h": h.astype(np.int8)}
    if targets:
        y = Yt_[ri, ti]
        pc = PCm[ri, ti]
        d.update({"y": y, "y_pc_uplift": np.where(pc, y * PC_UPLIFT, y), "w_train": Wm[ri, ti], "w_train_pc": Wpcm[ri, ti],
                  "Is_PC_target": pc.astype(np.int8)})
    for c in ["Product_Family", "Business_Unit", "Size_Class", "Powertrain_Application", "Sales_Channel"]:
        d[c] = pd.Categorical.from_codes(STATIC[c][ri], CATS[c])
    d["Customer_Name"] = pd.Categorical.from_codes(cust, CATS["Customer_Name"])
    for k in HIST_NUM:
        d[k] = hf[k][ri]
    d["SB_Class_24"] = pd.Categorical.from_codes(hf["SB_Class_24"][ri], CATS["SB_Class_24"])
    d["months_since_customer_switch"] = ti - np.where(np.nan_to_num(switch_mi, nan=1e9) <= o, switch_mi, np.nan)[ri]
    d["si_region_t"] = SIR[reg_id[ri], cal]
    d["si_famreg_t"] = SIF[fr_id[ri], cal]
    d["level_si_12"] = hf["roll_mean_12"][ri] * d["si_famreg_t"]
    last3 = SIF[:, [(o - 2) % 12, (o - 1) % 12, o % 12]].mean(1)
    d["level_si_3"] = hf["roll_mean_3"][ri] / last3[fr_id[ri]] * d["si_famreg_t"]
    m1 = ti - 12 * np.ceil(h / 12).astype(int)
    a, b = hf["Ylev"][ri, m1], hf["Ylev"][ri, m1 - 12]
    d["y_same_month"] = a
    d["y_same_month_mean2"] = np.nanmean(np.c_[a, b], 1)
    d["month"], d["quarter"], d["year"] = cal + 1, cal // 3 + 1, 2019 + ti // 12
    gap = ti - hf["last_order_mi"][ri]
    cyc = hf["Order_Cycle_24"][ri]
    d["months_from_last_order_t"] = gap
    d["phase_on"] = np.where(np.isfinite(gap) & np.isfinite(cyc), np.mod(gap, np.where(np.isfinite(cyc), cyc, 1)) == 0, False)
    d.update(event_features(ri, ti, cust))
    d.update(macro_features(ri, ti))
    d.update(lifecycle_features(o, ri, ti, Yh_, hf))
    d.update({k: v[ri] for k, v in group_features(Yh_, o, hf).items()})
    df = pd.DataFrame(d)
    for c in df.columns:
        if c in INT8:
            df[c] = df[c].astype(np.int8)
        elif c in ("y", "y_pc_uplift") or (df[c].dtype.kind == "f" and c not in ("Origin", "Date")):
            df[c] = df[c].astype(np.float32)
        elif df[c].dtype.kind == "i" and c not in ("h", "w_train", "w_train_pc", "Is_PC_target"):
            df[c] = df[c].astype(np.float32)
    return df


def grid_rows(o):
    ri, ti = [], []
    for h in range(1, min(H, LAST_MI - o) + 1):
        s = np.nonzero(G[:, o + h])[0]
        ri.append(s); ti.append(np.full(len(s), o + h))
    return np.concatenate(ri), np.concatenate(ti)


t0 = time.time()
train = pd.concat([build_rows(o, *grid_rows(o), Yh, Yt) for o in ORIGINS], ignore_index=True)
tk = test[SERIES + ["Date", "mi"]].merge(univ[SERIES + ["sidx"]], on=SERIES, how="left", validate="many_to_one")
assert tk["sidx"].notna().all() and len(tk) == len(test)
test_feat = build_rows(TEST_ORIGIN, tk["sidx"].to_numpy(), tk["mi"].to_numpy(), Yh, Yt, targets=False)
print(f"Built in {time.time() - t0:.1f}s | train {train.shape[0]:,} rows x {train.shape[1]} columns "
      f"({train.memory_usage(deep=True).sum() / 1e6:.0f} MB) | test {test_feat.shape[0]:,} x {test_feat.shape[1]}")
print("Target year values, train:", sorted(train["year"].unique().tolist()), "| test:", sorted(test_feat["year"].unique().tolist()))
assert (test_feat["Date"].dt.strftime("%Y-%m").to_numpy() == pd.read_csv(RAW + "test.csv")["Date"].to_numpy()).all()
assert (test_feat["SKU_ID"].astype(str).to_numpy() == test["SKU_ID"].to_numpy()).all()
assert (test_feat["Region"].astype(str).to_numpy() == test["Region"].to_numpy()).all()
assert test_feat["h"].between(1, 19).all() and test_feat[SERIES].drop_duplicates().shape[0] == 3068
assert not train.duplicated(["Origin", "Date", "SKU_ID", "Region"]).any()
print("Test keys equal test.csv row by row; h from", test_feat["h"].min(), "to", test_feat["h"].max(),
      "| test series:", test_feat[SERIES].drop_duplicates().shape[0])
print("Train: w_train = 1 on", f"{int(train['w_train'].sum()):,}", f"rows ({train['w_train'].mean() * 100:.2f}%), unknown y",
      f"{int(train['y'].isna().sum()):,}, Possible_Constraint targets {int(train['Is_PC_target'].sum()):,}")
print("dtypes:", train.dtypes.astype(str).value_counts().to_dict())
''', heading="## 10. Assemble the tables")

code("assemble_charts", """
Three checks on the assembled training table. Left: rows per origin and horizon (later origins lose horizons because targets stop at 2026-10). Middle: the `SB_Class_24` mix per origin, which shows how the class labels move when they are recomputed at each origin. Right: the correlation between the seasonal level `level_si_12` (and the plain `roll_mean_12`) and `y` by horizon, on rows with `w_train = 1`; the signal should decay slowly with `h`.
""", r'''
fig, axes = plt.subplots(1, 3, figsize=(19, 5))
rph = train.groupby([train["Origin"].dt.strftime("%Y-%m"), "h"]).size().unstack(fill_value=0)
sns.heatmap(rph / 1000, cmap="Blues", ax=axes[0], cbar_kws={"label": "rows (thousands)"})
axes[0].set_title("Training rows per origin and horizon")
axes[0].set_ylabel("Origin")
mix = pd.crosstab(train.loc[train["h"] == 1, "Origin"].dt.strftime("%Y-%m"), train.loc[train["h"] == 1, "SB_Class_24"],
                  normalize="index") * 100
mix.plot.bar(stacked=True, ax=axes[1], width=0.85, color=["tab:green", "tab:orange", "tab:blue", "tab:red", "grey"])
axes[1].set_ylabel("% of series (rows with h = 1)")
axes[1].set_title("SB_Class_24 mix per origin")
axes[1].legend(fontsize=7)
ok = (train["w_train"] == 1) & train["y"].notna()
corr = train.loc[ok, ["h", "y", "level_si_12", "roll_mean_12", "lag_0"]].groupby("h").apply(
    lambda g: pd.Series({c: g[c].corr(g["y"]) for c in ["level_si_12", "roll_mean_12", "lag_0"]}), include_groups=False)
corr.plot(ax=axes[2], marker="o")
axes[2].set_xlabel("h (months ahead)")
axes[2].set_ylabel("Pearson correlation with y")
axes[2].set_title("Signal of level features by horizon")
plt.tight_layout()
plt.show()
display(corr.iloc[[0, 2, 5, 11, 18]].round(3))
raw_ac = {}
for k in [1, 2, 3, 6, 12]:
    a_, b_ = Yh[:, k:].ravel(), Yh[:, :-k].ravel()
    okk = ~np.isnan(a_) & ~np.isnan(b_)
    raw_ac[k] = round(float(np.corrcoef(a_[okk], b_[okk])[0, 1]), 3)
print("Pooled correlation of y_hist with itself k months earlier (all series, all months):", raw_ac)
display(mix.iloc[[0, 4, 8, 12, 16, 21]].round(1))
''')
concl("concl_assemble")

# ---------------------------------------------------------------------------
code("test_leakage", """
(a) Leakage test. For the 2023-03 origin, every value of `y`, `y_hist` (and the target matrix used for the seasonal index) after the origin is replaced with random noise, and the rows are rebuilt. Every feature column must be identical to the original build; only the target columns `y` and `y_pc_uplift` may change. Macro and event inputs are left untouched because they are target-month inputs known in advance.
""", r'''
o_t = BACKTEST[0]
rng = np.random.default_rng(42)
Yt_n, Yh_n = Yt.copy(), Yh.copy()
Yt_n[:, o_t + 1:] = rng.uniform(0, 5000, size=Yt_n[:, o_t + 1:].shape)
Yh_n[:, o_t + 1:] = rng.uniform(0, 5000, size=Yh_n[:, o_t + 1:].shape)
ri_t, ti_t = grid_rows(o_t)
orig = build_rows(o_t, ri_t, ti_t, Yh, Yt)
noisy = build_rows(o_t, ri_t, ti_t, Yh_n, Yt_n)
TARGETS = ["y", "y_pc_uplift", "w_train", "w_train_pc", "Is_PC_target"]
same = {c: orig[c].equals(noisy[c]) for c in orig.columns}
changed = [c for c, s in same.items() if not s]
print(f"Origin {MONTHS[o_t]:%Y-%m}: {len(orig):,} rows, {len(orig.columns)} columns compared; columns that changed: {changed}")
assert set(changed) <= {"y", "y_pc_uplift"}, f"leakage in {set(changed) - {'y', 'y_pc_uplift'}}"
assert "y" in changed, "the noise did not reach the targets, test is not meaningful"
print("Leakage test passed: all", len(orig.columns) - len(changed), "non-target columns are identical.")
''', heading="## 11. Leakage and consistency tests")

code("test_recompute", """
(b) Recompute `roll_mean_12`, `months_since_last_order` and `lag_0` for 50 random series at 3 origins directly from `clean_monthly` with pandas (masked `y_hist`, post-switch months for the level features), and compare with the training table (rows with `h = 1`).
""", r'''
rs = np.random.default_rng(7)
bad, n_checked = 0, 0
for o in [ts_mi(pd.Timestamp("2022-03-01")), HOLDOUT, ORIGINS[-1]]:
    od = MONTHS[o]
    tab = train[(train["Origin"] == od) & (train["h"] == 1)].set_index(SERIES)
    pick = tab.index[rs.choice(len(tab), 50, replace=False)]
    for sku_, reg_ in pick:
        s = cm[(cm["SKU_ID"] == sku_) & (cm["Region"] == reg_) & (cm["Date"] <= od)]
        msw = switch_mi[univ.index[(univ["SKU_ID"] == sku_) & (univ["Region"] == reg_)][0]]
        lev = s[s["mi"] >= msw] if np.isfinite(msw) and msw <= o else s
        rm12 = lev.loc[lev["Date"] > od - pd.DateOffset(months=12), "y_hist"].mean()
        l0 = lev.loc[lev["Date"] == od, "y_hist"]
        l0 = l0.iloc[0] if len(l0) else np.nan
        pos = s.loc[s["y_hist"] > 0, "mi"]
        msl = o - pos.max() if len(pos) else np.nan
        row = tab.loc[(sku_, reg_)]
        for name, exp in [("roll_mean_12", rm12), ("lag_0", l0), ("months_since_last_order", msl)]:
            got = row[name]
            n_checked += 1
            if not ((np.isnan(exp) and np.isnan(got)) or abs(exp - got) <= 1e-3 * max(1, abs(exp))):
                bad += 1
                print("mismatch", od.date(), sku_, reg_, name, exp, got)
print(f"Values checked: {n_checked}, mismatches: {bad}")
assert bad == 0
''')

code("test_profile", """
(c) At the 2026-10 origin, `Last12_Demand` and `months_since_last_order` should agree with `series_profile.parquet` (computed by 03_eda on unmasked `y` over the full history). Differences can only come from masked cells.
""", r'''
p93 = univ[SERIES].assign(Last12_04=hf93["Last12_Demand"], MSL_04=hf93["months_since_last_order"])[hist] \
    .merge(sp[SERIES + ["Last12_Demand", "Months_Since_Last_Order"]], on=SERIES)
d_l12 = ~np.isclose(p93["Last12_04"], p93["Last12_Demand"])
d_msl = ~np.isclose(p93["MSL_04"], p93["Months_Since_Last_Order"])
print(f"History series compared: {len(p93):,} | Last12_Demand differs: {int(d_l12.sum())} | months_since_last_order differs: {int(d_msl.sum())}")
if d_msl.any():
    dd = p93[d_msl].copy()
    dd["last_order_03"] = [MONTHS[LAST_MI - int(v)].strftime("%Y-%m") for v in dd["Months_Since_Last_Order"]]
    dd["last_order_04"] = [MONTHS[LAST_MI - int(v)].strftime("%Y-%m") if np.isfinite(v) else "none" for v in dd["MSL_04"]]
    display(dd.head(10))
    lo = cm.merge(dd[SERIES], on=SERIES)
    lo = lo[lo["y"] > 0].sort_values("Date").groupby(SERIES).tail(1)
    print("Flags of the 03_eda last-order cell for the differing series:",
          {f: int(lo[f].sum()) for f in ["Possible_Constraint", "Is_COVID", "Is_One_Off_Order"]})
assert not d_l12.any(), "Last12_Demand should match: there are no masked cells in 2025-11..2026-10"
''')

code("test_tables", """
(d) Training rows have `Origin < Date <= 2026-10` and `h` equals the month difference; test rows have `h` from 1 to 19 and `Date` 2026-11 to 2028-05. (e) No feature column is entirely `NaN`; the table gives the `NaN` share per feature group in the training and test tables.
""", r'''
mdiff = lambda df: (df["Date"].dt.year - df["Origin"].dt.year) * 12 + df["Date"].dt.month - df["Origin"].dt.month
assert (train["Date"] > train["Origin"]).all() and (train["Date"] <= LAST_MONTH).all()
assert (mdiff(train) == train["h"]).all() and (mdiff(test_feat) == test_feat["h"]).all()
assert test_feat["Date"].min() == pd.Timestamp("2026-11-01") and test_feat["Date"].max() == END
print("Date and horizon checks passed for", f"{len(train):,}", "training and", f"{len(test_feat):,}", "test rows.")
GROUPS = {
    "key": ["Origin", "Date", "SKU_ID", "Region", "h"],
    "target": ["y", "y_pc_uplift", "w_train", "w_train_pc", "Is_PC_target"],
    "static": ["Product_Family", "Business_Unit", "Size_Class", "Powertrain_Application", "Sales_Channel", "Customer_Name"],
    "history": ["lag_0", "lag_1", "lag_2", "lag_5", "lag_11", "roll_mean_3", "roll_mean_6", "roll_mean_12", "roll_mean_24",
                "roll_median_6", "roll_median_12", "roll_std_12", "roll_max_12", "n_known_12", "nz_mean_12", "ewma_03",
                "momentum_3_12", "yoy_12", "Total_Demand", "Last12_Demand", "series_age", "has_history", "months_since_customer_switch"],
    "intermittency": ["zero_share_24", "ADI_24", "CV2_24", "SB_Class_24", "Order_Cycle_24", "months_since_last_order", "dormant",
                      "months_from_last_order_t", "phase_on"],
    "seasonal": ["si_region_t", "si_famreg_t", "level_si_12", "level_si_3", "y_same_month", "y_same_month_mean2"],
    "calendar": ["month", "quarter", "year"],
    "event": ["ramadan_share", "lny_share", "na_retooling", "eu_shutdown", "orion_na_shutdown", "helios_india_line2", "nexon_strike",
              "red_sea_export", "prebuy", "post_prebuy_dip", "price_change_pct", "price_announce_large", "months_since_region_entry"],
    "macro": list(MACRO) + ["family_lead_macro", "family_lead_sign"],
    "lifecycle": ["months_since_launch", "months_to_eol", "after_eol", "is_successor", "is_predecessor", "pred_sku_level",
                  "months_since_successor_launch", "pred_taper", "frc_total_12", "frc_share", "cold_split_share"],
    "group_trend": GT_COLS,
}
grouped = [c for g in GROUPS.values() for c in g]
assert sorted(grouped) == sorted(train.columns), set(train.columns) ^ set(grouped)
assert set(test_feat.columns) == set(train.columns) - set(GROUPS["target"])
FEATURES = [c for g, cols in GROUPS.items() if g not in ("key", "target") for c in cols]
all_nan = [c for c in FEATURES if train[c].isna().all() or test_feat[c].isna().all()]
print("Feature columns:", len(FEATURES), "| entirely NaN in train or test:", all_nan)
assert not [c for c in FEATURES if train[c].isna().all()], "a feature is entirely NaN in train"
nan_tab = pd.DataFrame({g: {"columns": len(c), "train_nan_pct": train[c].isna().mean().mean() * 100,
                            "test_nan_pct": test_feat[c].isna().mean().mean() * 100,
                            "max_col_train_nan_pct": train[c].isna().mean().max() * 100}
                        for g, c in GROUPS.items() if g not in ("key", "target")}).T
display(nan_tab.round(2))
print("Most NaN feature columns in train (%):", (train[FEATURES].isna().mean() * 100).sort_values(ascending=False).head(8).round(2).to_dict())
print("Event rows that are non-zero, train / test:",
      {c: (int((train[c] != 0).sum()), int((test_feat[c] != 0).sum())) for c in GROUPS["event"][:-1]})
print("Columns entirely NaN in test only (expected when the item never occurs in the test window):", all_nan)
''')
concl("concl_tests")

# ---------------------------------------------------------------------------
code("export", """
Write the tables. `features_pc_uplift.parquet` holds the keys plus every column computed from demand history (including five of the six group trend columns), recomputed on `y_hist_pc`, for the Electrical Assemblies rows at all 22 training origins and for the Electrical Assemblies rows of the test origin 2026-10 (same order as in `features_test`), so 05 can swap the whole x1.28 variant in, training and test alike. `reg_trend_12_24` stays out of the swap: a region total also holds the other families, whose rows are not in this table, so recomputing it only on the Electrical Assemblies rows would give one region at one origin two different values. All origins are needed: the windowed columns stop differing once the 24-month lookback leaves the shortage, but `Total_Demand`, `series_age` and `ewma_03` read the full history and keep differing. The table below shows that share per column at selected origins. `feature_dictionary.csv` describes every column of `features_train`, and `origin_summary.csv` gives rows, series, horizons and masked share per origin.
""", r'''
PC_COLS = GROUPS["history"] + GROUPS["intermittency"] + ["level_si_12", "level_si_3", "y_same_month", "y_same_month_mean2",
                                                          "pred_sku_level", "frc_total_12", "frc_share", "cold_split_share"] + [c for c in GROUPS["group_trend"] if c != "reg_trend_12_24"]
pc_origins = list(ORIGINS)
pc_parts, pc_diff = [], {}
DIFF_COLS = ["roll_mean_12", "lag_0", "n_known_12", "zero_share_24", "Total_Demand", "series_age", "ewma_03", "fam_trend_12_24",
             "fr_share_12"]


def diff_share(new, old):
    return {c: float((~np.isclose(new[c].to_numpy(float), old[c].to_numpy(float), equal_nan=True)).mean() * 100) for c in DIFF_COLS}


for o in pc_origins:
    ri, ti = grid_rows(o)
    keep = ela[ri]
    part = build_rows(o, ri[keep], ti[keep], Yh_pc, Yt)[GROUPS["key"] + PC_COLS]
    base = train[(train["Origin"] == MONTHS[o]) & (train["Product_Family"] == "Electrical Assemblies")]
    assert np.array_equal(part[["SKU_ID", "Region", "h"]].astype(str).to_numpy(), base[["SKU_ID", "Region", "h"]].astype(str).to_numpy())
    pc_diff[MONTHS[o].strftime("%Y-%m")] = diff_share(part, base)
    pc_parts.append(part)
# test origin: the Electrical Assemblies rows of test.csv, same order as in features_test
keep_t = ela[tk["sidx"].to_numpy()]
part = build_rows(TEST_ORIGIN, tk["sidx"].to_numpy()[keep_t], tk["mi"].to_numpy()[keep_t], Yh_pc, Yt, targets=False)[GROUPS["key"] + PC_COLS]
pc_diff[f"{LAST_MONTH:%Y-%m} (test)"] = diff_share(part, test_feat[keep_t])
pc_parts.append(part)
pc_tab = pd.concat(pc_parts, ignore_index=True)
n_ela = int((train["Product_Family"] == "Electrical Assemblies").sum()), int(keep_t.sum())
assert len(pc_tab) == sum(n_ela)
print(f"PC uplift table: {len(pc_tab):,} rows = {n_ela[0]:,} training rows (all {len(pc_origins)} origins) + {n_ela[1]:,} test rows "
      f"(origin 2026-10); {len(PC_COLS)} swap columns")
print("Share of Electrical Assemblies rows (%) where the uplift column differs from the mask column, selected origins:")
display(pd.DataFrame(pc_diff).T.loc[["2021-06", "2022-06", "2024-06", "2024-09", "2025-03", "2026-09", "2026-10 (test)"]].round(1))

DESC = {
    "Origin": "forecast origin month (features use data up to and including it)", "Date": "target month",
    "SKU_ID": "SKU", "Region": "region", "h": "months ahead, Date minus Origin (1..19)",
    "y": "target: Units_Demand with Likely_Zero_Order = 0, NaN if unknown", "y_pc_uplift": "target, Possible_Constraint cells x1.28",
    "w_train": "1 if y known and not COVID, one-off or Possible_Constraint (mask treatment)",
    "w_train_pc": "1 if y known and not COVID or one-off (uplift treatment)", "Is_PC_target": "target cell is Possible_Constraint",
    "Product_Family": "product family", "Business_Unit": "business unit", "Size_Class": "size class",
    "Powertrain_Application": "EV, ICE or Universal", "Sales_Channel": "sales channel", "Customer_Name": "customer at the origin",
    "lag_0": "y_hist at the origin month", "lag_1": "y_hist 1 month before the origin", "lag_2": "y_hist 2 months before the origin",
    "lag_5": "y_hist 5 months before the origin", "lag_11": "y_hist 11 months before the origin",
    "roll_mean_3": "mean of y_hist over the last 3 months", "roll_mean_6": "mean over the last 6 months",
    "roll_mean_12": "mean over the last 12 months", "roll_mean_24": "mean over the last 24 months",
    "roll_median_6": "median over the last 6 months", "roll_median_12": "median over the last 12 months",
    "roll_std_12": "std over the last 12 months", "roll_max_12": "max over the last 12 months",
    "n_known_12": "known y_hist cells in the last 12 months (post-switch months only for switched series)", "nz_mean_12": "mean of non-zero months in the last 12 (order size)",
    "ewma_03": "exponential level, alpha 0.3, known months to the origin", "momentum_3_12": "roll_mean_3 / roll_mean_12",
    "yoy_12": "roll_mean_12 / mean of the 12 months before", "Total_Demand": "sum of y_hist to the origin",
    "Last12_Demand": "sum of y_hist over the last 12 months", "series_age": "months since the first known month",
    "has_history": "any known y_hist to the origin", "months_since_customer_switch": "target month minus the customer switch month (switch at or before the origin)",
    "zero_share_24": "share of zero months in the last 24, from the first order month", "ADI_24": "average demand interval, last 24 months",
    "CV2_24": "squared CV of non-zero sizes, last 24 months", "SB_Class_24": "Syntetos-Boylan class, last 24 months (too_few_orders: under 2 order months; no_history: no known month)",
    "Order_Cycle_24": "modal gap between order months, last 24 months (1..12)", "months_since_last_order": "origin minus the last positive month",
    "dormant": "months_since_last_order >= 6", "months_from_last_order_t": "target month minus the last positive month",
    "phase_on": "months_from_last_order_t is a multiple of Order_Cycle_24",
    "si_region_t": "region seasonal index of the target month, at the origin", "si_famreg_t": "family x region index (shrunk), target month",
    "level_si_12": "roll_mean_12 x si_famreg_t", "level_si_3": "deseasonalised roll_mean_3 x si_famreg_t",
    "y_same_month": "y_hist in the latest month with the target's calendar month, at or before the origin",
    "y_same_month_mean2": "mean of y_same_month and the same month one year earlier",
    "month": "target calendar month", "quarter": "target quarter", "year": "target year",
    "ramadan_share": "share of the target month in Ramadan (MEA rows only)", "lny_share": "share in Lunar New Year (Asia Pacific rows only)",
    "na_retooling": "North America July retooling (NA rows)", "eu_shutdown": "Europe August shutdown (Europe rows)",
    "orion_na_shutdown": "EV-062 Orion Driveline NA shutdown 2027-07/08", "helios_india_line2": "EV-052 Helios Auto Parts India second line, from 2025-09",
    "nexon_strike": "EV-038 Nexon Motor Group Europe strike 2023-10/11", "red_sea_export": "EV-039 Red Sea disruption, Export to Europe or MEA, 2024-01..03",
    "prebuy": "pre-buy months 2022-11 and 2022-12", "post_prebuy_dip": "dip month 2023-01", "price_change_pct": "January list-price increase in %",
    "price_announce_large": "large price increase announced (EV-030, 2022-11)", "months_since_region_entry": "months since the region opened (MEA 2022-01)",
    "pmi_d12_lag2": "ISM PMI 12-month change at t-2", "pmi_d12_lag3": "ISM PMI 12-month change at t-3",
    "nvo_d12_lag2": "new vehicle orders 12-month change at t-2", "nvo_d12_lag3": "new vehicle orders 12-month change at t-3",
    "autoprod_yoy_lag2": "auto production YoY % at t-2", "autoprod_yoy_lag3": "auto production YoY % at t-3",
    "util_d12_lag0": "industrial utilisation 12-month change at t", "util_d12_lag1": "at t-1", "util_d12_lag2": "at t-2",
    "ev_index": "EV adoption index at t", "ev_index_d12": "EV adoption index 12-month change at t",
    "family_lead_macro": "family lead indicator (macro_best_lag.csv) 12-month change at its lag", "family_lead_sign": "sign of that correlation",
    "months_since_launch": "target minus Launch_Date (First_Date if launched before 2019)", "months_to_eol": "EOL month minus target",
    "after_eol": "target after the EOL month", "is_successor": "SKU replaces another SKU", "is_predecessor": "SKU is replaced by a successor",
    "pred_sku_level": "predecessor SKU mean monthly total over the 12 months to the origin",
    "months_since_successor_launch": "target minus the successor's launch (predecessors)",
    "pred_taper": "target between the successor launch and own EOL", "frc_total_12": "family-region-channel mean monthly y_hist, last 12 months",
    "frc_share": "series share of its family-region-channel group, last 12 months",
    "cold_split_share": "split of the SKU total over its series without history (by frc_total_12)",
    "fr_level_12": "family x region mean monthly y_hist total (coverage-scaled), last 12 months",
    "fr_trend_12_24": "family x region scaled total: 12-month mean / 24-month mean",
    "fam_trend_12_24": "family scaled total: 12-month mean / 24-month mean",
    "reg_trend_12_24": "region scaled total: 12-month mean / 24-month mean",
    "fr_share_12": "Last12_Demand / family x region y_hist sum, last 12 months",
    "fr_share_change": "fr_share_12 / the same share in months 13 to 24 before the origin",
}
FROM = {"key": "key", "target": "target (not a feature)", "static": "static", "history": "origin history",
        "intermittency": "origin history", "seasonal": "origin history + target month", "calendar": "target month",
        "event": "target month", "macro": "target month", "lifecycle": "static + target month + origin history",
        "group_trend": "origin history"}
dict_rows = []
for g, cols in GROUPS.items():
    for c in cols:
        safe = "not a feature" if g in ("key", "target") else "yes"
        if g == "macro":
            safe = "yes; values in the test window are projections" + ("; lag chosen on full history" if c.startswith("family_lead") else "")
        if c == "year":
            safe = "yes; but test years 2027 and 2028 never occur in training (extrapolation), see the section 10 decision"
        dict_rows.append({"column": c, "group": g, "dtype": str(train[c].dtype), "description": DESC[c],
                          "computed_from": FROM[g], "leakage_safe": safe})
fdict = pd.DataFrame(dict_rows)
train_sid = train["SKU_ID"].cat.codes.astype(np.int32) * 10 + train["Region"].cat.codes
osum = train.assign(sid=train_sid).groupby("Origin").agg(rows=("h", "size"), series=("sid", "nunique"),
                                   horizons=("h", "max"), share_masked=("w_train", lambda s: 1 - s.mean()),
                                   share_unknown_y=("y", lambda s: s.isna().mean())).reset_index()
osum = pd.concat([osum, pd.DataFrame([{"Origin": LAST_MONTH, "rows": len(test_feat), "series": 3068, "horizons": 19,
                                        "share_masked": np.nan, "share_unknown_y": np.nan}])], ignore_index=True)
osum["role"] = ["test" if o == LAST_MONTH else "backtest" if o in MONTHS[BACKTEST] else "holdout" if o == MONTHS[HOLDOUT] else "train"
                for o in osum["Origin"]]

train.to_parquet(DATA + "features_train.parquet", index=False)
test_feat.to_parquet(DATA + "features_test.parquet", index=False)
pc_tab.to_parquet(DATA + "features_pc_uplift.parquet", index=False)
fdict.to_csv(OUT_FEAT + "feature_dictionary.csv", index=False, lineterminator="\n")
osum.to_csv(OUT_FEAT + "origin_summary.csv", index=False, lineterminator="\n")
for f, n in [(DATA + "features_train.parquet", len(train)), (DATA + "features_test.parquet", len(test_feat)),
             (DATA + "features_pc_uplift.parquet", len(pc_tab)), (DATA + "cold_start_base.csv", len(cold_base)),
             (OUT_FEAT + "feature_dictionary.csv", len(fdict)), (OUT_FEAT + "origin_summary.csv", len(osum))]:
    print(f"{f.replace('../', '')}: {n:,} rows, {os.path.getsize(f) / 1e6:.2f} MB")
display(osum.round(4))
print("Feature dictionary by group:", fdict["group"].value_counts().to_dict())
''', heading="## 12. Export")

md(RESULTS.get("summary", "## 13. Summary\n\nPending."))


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
