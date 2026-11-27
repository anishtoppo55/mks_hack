"""Build notebooks/03_eda.ipynb from cell definitions.

Same pattern as the cleaning builder: each code cell is preceded by a markdown cell
with **Purpose:** and **Result:**. Result text and the Conclusion / Decision cells
live in results.py (RESULTS dict keyed by cell id) so they can be filled in after a
first execution.

Run from workspace root:
.venv/bin/python .agents/tasks/task-eda-notebook/build_eda_notebook.py
"""
import importlib.util
import os

import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
NB_PATH = os.path.join(ROOT, "notebooks", "03_eda.ipynb")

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
    md(RESULTS.get(key, "**Conclusion:** Pending.\n\n**Decision for 04/05:** Pending."))


# ---------------------------------------------------------------------------
md(RESULTS.get("title", "# 03 Exploratory data analysis\n\nPending."))

# ---------------------------------------------------------------------------
code("setup", """
Load the libraries and set the folders. Paths are relative to `notebooks/`. `OUT` is the folder for the EDA tables that 04_features and the dashboard read. `mi` is a month counter (0 = 2019-01) that makes month gaps easy to compute.
""", r'''
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 120)
pd.set_option("display.width", 220)
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")

DATA = "../data/processed/"
RAW = "../student_data/"
OUT = "../reports/eda/"
os.makedirs(OUT, exist_ok=True)

FIRST_MONTH = pd.Timestamp("2019-01-01")
LAST_MONTH = pd.Timestamp("2026-10-01")
KEY = ["Date", "SKU_ID", "Region"]
SERIES = ["SKU_ID", "Region"]


def month_index(dates):
    return (dates.dt.year - 2019) * 12 + dates.dt.month - 1


LAST_MI = (LAST_MONTH.year - 2019) * 12 + LAST_MONTH.month - 1
''', heading="## 1. Setup and load")

code("load", """
Load the 02_cleaning outputs and `test.csv`, and add the product attributes (`Powertrain_Application`, `Size_Class`, `Launch_Date`, `EOL_Date`, `Replaces_SKU`) from `sku_master_clean`. `known` marks cells where demand is known (`Demand_Status` observed or zero_order). Unknown and missing cells stay `NaN`: every total below either shows known cells only with a coverage column, or scales by coverage. The assert confirms the grid is complete inside each series, so shifting by one row means moving one month.
""", r'''
cm = pd.read_parquet(DATA + "clean_monthly.parquet")
sku = pd.read_parquet(DATA + "sku_master_clean.parquet")
stock = pd.read_parquet(DATA + "stockouts_clean.parquet")
macro = pd.read_parquet(DATA + "macro_clean.parquet")
ev_month = pd.read_parquet(DATA + "events_monthly.parquet")
ev = pd.read_parquet(DATA + "events_clean.parquet")
test = pd.read_csv(RAW + "test.csv")
test["Date"] = pd.to_datetime(test["Date"], format="%Y-%m")

cm = cm.merge(sku[["SKU_ID", "Powertrain_Application", "Size_Class", "Launch_Date", "EOL_Date", "Replaces_SKU"]],
              on="SKU_ID", how="left", validate="many_to_one")
cm = cm.sort_values(SERIES + ["Date"]).reset_index(drop=True)
cm["mi"] = month_index(cm["Date"])
assert (cm.groupby(SERIES)["mi"].diff().dropna() == 1).all(), "grid has gaps inside a series"
known = cm["Demand_Status"].isin(["observed", "zero_order"])

for name, df in [("clean_monthly", cm), ("sku_master_clean", sku), ("stockouts_clean", stock),
                 ("macro_clean", macro), ("events_monthly", ev_month), ("events_clean", ev), ("test", test)]:
    print(f"{name}: {df.shape[0]:,} rows x {df.shape[1]} columns")
hist_series = cm[SERIES].drop_duplicates()
test_series = test[SERIES].drop_duplicates()
cold = test_series.merge(hist_series, how="left", indicator=True).query("_merge == 'left_only'")
print(f"\nHistory series: {len(hist_series):,}; test series: {len(test_series):,}; "
      f"test series without history: {len(cold)}")
split = cm["Demand_Status"].value_counts().to_frame("cells")
split["share_pct"] = split["cells"] / len(cm) * 100
display(split)
''')

# ---------------------------------------------------------------------------
code("lzo_overview", """
Handed-over question from 02_cleaning: what are the 600 `Likely_Zero_Order` cells? They have unknown units but price 0 and revenue 0, which is the pattern of every true zero-order row. This cell shows where they sit (region, year, overlap with the Latin America ERP migration flag).
""", r'''
lzo = cm["Likely_Zero_Order"]
print("Likely_Zero_Order cells:", lzo.sum(), "| Demand_Status:", cm.loc[lzo, "Demand_Status"].value_counts().to_dict())
print("Also Is_ERP_Migration:", (lzo & cm["Is_ERP_Migration"]).sum())
print("Price and revenue of these cells:", cm.loc[lzo, ["Unit_Price_USD", "Revenue_USD"]].abs().max().to_dict())
print("Series with at least one such cell:", cm.loc[lzo, SERIES].drop_duplicates().shape[0])
tab = pd.crosstab(cm.loc[lzo, "Region"], cm.loc[lzo, "Date"].dt.year, margins=True)
display(tab)
share_cells = cm.groupby("Region").size()
print("Cells per 1,000 grid cells by region:")
print((cm[lzo].groupby("Region").size() / share_cells * 1000).round(2).to_string())
''', heading="## 2. Handed-over question: are the Likely_Zero_Order cells zeros?")

code("lzo_evidence", """
Compare the `Likely_Zero_Order` cells with true zero-order cells and with observed (positive) cells on three tests. (a) The zero rate of their series on known cells. (b) What the months before and after look like: in an order cycle a zero usually sits between positive months. (c) For series with a bi-monthly or quarterly cycle (modal gap of 2 or 3 months between orders), whether the cell falls on the month phase where that series usually orders. A cell that behaves like the zero-order cells on all three tests is very likely a zero.
""", r'''
pos = cm["Units_Demand"] > 0
cm["series_zero_rate"] = (cm["Units_Demand"].eq(0) & known).groupby([cm["SKU_ID"], cm["Region"]]).transform("sum") \
    / known.groupby([cm["SKU_ID"], cm["Region"]]).transform("sum")
g = cm.groupby(SERIES)["Units_Demand"]
prev_y, next_y = g.shift(1), g.shift(-1)


def modal_gap(mis):
    gaps = np.diff(mis)
    if len(gaps) == 0:
        return np.nan
    vals, counts = np.unique(gaps, return_counts=True)
    return vals[np.argmax(counts)]


pos_cells = cm.loc[pos, SERIES + ["mi"]]
cycle = pos_cells.groupby(SERIES)["mi"].apply(lambda s: modal_gap(s.to_numpy())).rename("cycle")
cm = cm.merge(cycle, left_on=SERIES, right_index=True, how="left")
cyc = cm["cycle"].isin([2, 3])
phase_df = cm.loc[pos & cyc, SERIES + ["mi", "cycle"]].copy()
phase_df["ph"] = phase_df["mi"] % phase_df["cycle"]
phase = phase_df.groupby(SERIES)["ph"].agg(lambda s: s.mode().iloc[0]).rename("phase")
cm = cm.merge(phase, left_on=SERIES, right_index=True, how="left")
on_phase = cyc & ((cm["mi"] % cm["cycle"]) == cm["phase"])

groups = {"Likely_Zero_Order": lzo, "zero_order": cm["Demand_Status"].eq("zero_order"),
          "observed (positive)": cm["Demand_Status"].eq("observed") & pos}
rows = []
for name, m in groups.items():
    rows.append({
        "group": name, "cells": int(m.sum()),
        "series_zero_rate_pct": cm.loc[m, "series_zero_rate"].mean() * 100,
        "prev_zero_pct": (prev_y[m] == 0).mean() * 100, "prev_positive_pct": (prev_y[m] > 0).mean() * 100,
        "next_zero_pct": (next_y[m] == 0).mean() * 100, "next_positive_pct": (next_y[m] > 0).mean() * 100,
        "both_neighbours_positive_pct": ((prev_y[m] > 0) & (next_y[m] > 0)).mean() * 100,
        "cells_in_2_or_3_cycle_series": int((m & cyc).sum()),
        "on_order_phase_pct": on_phase[m & cyc].mean() * 100,
    })
lzo_evidence = pd.DataFrame(rows).set_index("group")
display(lzo_evidence.round(1))
print("Overall zero rate of known cells: %.1f%%" % (cm.loc[known, "Units_Demand"].eq(0).mean() * 100))
''')

code("lzo_apply", """
Apply the decision: the working target `y` equals `Units_Demand`, with the `Likely_Zero_Order` cells set to 0 (the flag stays, so 05 can still mask them in a sensitivity run). All later sections use `y`. The remaining unknown cells (ERP migration and missing rows) stay `NaN`.
""", r'''
cm["y"] = cm["Units_Demand"]
cm.loc[lzo, "y"] = 0.0
yk = cm["y"].notna()
print("Cells set to 0:", int(lzo.sum()))
print("Known y cells:", f"{yk.sum():,}", f"({yk.mean() * 100:.2f}% of {len(cm):,})")
left = cm.loc[~yk]
print("Still unknown:", len(left), "| by reason:",
      {"Is_ERP_Migration": int(left["Is_ERP_Migration"].sum()),
       "missing_row": int((left["Demand_Status"] == "missing_row").sum()),
       "other unknown_units": int(((left["Demand_Status"] == "unknown_units") & ~left["Is_ERP_Migration"]).sum())})
print("Zero rate of known y: %.2f%% (Units_Demand: %.2f%%)" % (cm.loc[yk, "y"].eq(0).mean() * 100,
                                                            cm.loc[known, "Units_Demand"].eq(0).mean() * 100))
''')
concl("concl_lzo")

# ---------------------------------------------------------------------------
code("monthly_totals", """
Monthly totals of `Units_Sold` (shipped) and `y` (unconstrained demand) on known cells, plus the share of grid cells with known demand. `y scaled` divides the known total by the coverage, which assumes unknown cells sell like the rest of that month. Shaded spans mark the known shocks: COVID lockdowns (2020-03 to 2020-06, with `Is_COVID` up to 2020-08), the chip shortage (2021-03 to 2022-09), pre-buying before the 9% increase (2022-11 to 2023-01), the Latin America ERP migration (2023-03 to 2023-05) and the MEA entry (2022-01).
""", r'''
mt = cm.groupby("Date").agg(cells=("y", "size"), known_cells=("y", "count"),
                            Units_Sold=("Units_Sold", "sum"), y=("y", "sum"))
mt["coverage_pct"] = mt["known_cells"] / mt["cells"] * 100
mt["y_scaled"] = mt["y"] / (mt["known_cells"] / mt["cells"])

SPANS = [("2020-03-01", "2020-06-01", "grey", "COVID lockdowns"), ("2020-07-01", "2020-08-01", "lightgrey", "Is_COVID tail"),
         ("2021-03-01", "2022-09-01", "orange", "Chip shortage (ELA)"), ("2022-11-01", "2023-01-01", "red", "Pre-buy and dip"),
         ("2023-03-01", "2023-05-01", "purple", "LatAm ERP")]
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(mt.index, mt["Units_Sold"], label="Units_Sold (shipped)", lw=1.2)
ax.plot(mt.index, mt["y"], label="y (demand, known cells)", lw=1.5)
ax.plot(mt.index, mt["y_scaled"], label="y scaled for coverage", lw=1, ls="--")
for a, b, c, lab in SPANS:
    ax.axvspan(pd.Timestamp(a) - pd.Timedelta(days=15), pd.Timestamp(b) + pd.Timedelta(days=15), color=c, alpha=0.2, label=lab)
ax.axvline(pd.Timestamp("2022-01-01"), color="green", ls=":", label="MEA entry")
ax.set_ylabel("Units per month")
ax2 = ax.twinx()
ax2.plot(mt.index, mt["coverage_pct"], color="black", lw=0.8, alpha=0.5)
ax2.set_ylabel("Known cells (%)")
ax2.set_ylim(94, 100.2)
ax.legend(loc="upper left", fontsize=8, ncol=2)
ax.set_title("Monthly totals 2019-01 to 2026-10 (black thin line: share of cells with known demand)")
plt.show()
print("Lowest coverage months:")
display(mt.nsmallest(4, "coverage_pct")[["cells", "known_cells", "coverage_pct", "y", "y_scaled"]].round(1))
''', heading="## 3. Q1 Monthly totals and shocks")

code("ela_chart", """
Electrical Assemblies (ELA) carry the chip shortage. This chart compares shipped units with demand per month, with the number of `Is_Stockout` cells (listed in the stockout file) and `Possible_Constraint` cells (shortage months not in the file, demand probably understated) on the second axis.
""", r'''
ela = cm[cm["Product_Family"] == "Electrical Assemblies"]
em = ela.groupby("Date").agg(Units_Sold=("Units_Sold", "sum"), y=("y", "sum"),
                             stockout_cells=("Is_Stockout", "sum"), possible_constraint=("Possible_Constraint", "sum"))
fig, ax = plt.subplots(figsize=(14, 4.5))
ax.plot(em.index, em["Units_Sold"], label="Units_Sold")
ax.plot(em.index, em["y"], label="y (demand)")
ax.axvspan(pd.Timestamp("2021-02-15"), pd.Timestamp("2022-09-15"), color="orange", alpha=0.15, label="EV-019 chip shortage")
ax.set_ylabel("Units per month")
ax2 = ax.twinx()
ax2.bar(em.index, em["possible_constraint"], width=20, color="red", alpha=0.3, label="Possible_Constraint cells")
ax2.bar(em.index, em["stockout_cells"], width=8, color="black", alpha=0.3, label="Is_Stockout cells")
ax2.set_ylabel("Cells")
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
ax.set_title("Electrical Assemblies: shipped vs demand")
plt.show()
w = em.loc["2021-03-01":"2022-09-01"]
print(f"Shortage window 2021-03..2022-09: Units_Sold {w['Units_Sold'].sum():,.0f}, y {w['y'].sum():,.0f}, "
      f"gap {w['y'].sum() - w['Units_Sold'].sum():,.0f} ({(w['y'].sum() / w['Units_Sold'].sum() - 1) * 100:.1f}%)")
print(f"Possible_Constraint cells: {int(w['possible_constraint'].sum()):,}; Is_Stockout cells: {int(w['stockout_cells'].sum()):,}")
''')

code("shocks", """
Put numbers on the shocks. COVID: demand in 2020-03 to 2020-08 against the same months of 2019. Pre-buying: each month is expressed as a ratio to the mean of February to October of the same year (months without pre-buy effects), and the ratio is compared with the same calendar month in reference years (2019, 2021, 2023 to 2026, leaving out 2020, the year being tested, and 2022/2023 where they hold the pre-buy). This removes the annual level and the MEA entry, so the uplift is the extra share over a normal November, December or January. The same test is run on 2023-12 and 2024-01 (4.5% increase in 2024, no announcement) and, as controls, on 2024-12/2025-01 and 2025-12/2026-01 (3.7% increases), to see how much these months move in a normal year.
""", r'''
ym = mt["y_scaled"].copy()
covid = pd.DataFrame({"2019": ym["2019-03-01":"2019-08-01"].to_numpy(), "2020": ym["2020-03-01":"2020-08-01"].to_numpy()},
                     index=["Mar", "Apr", "May", "Jun", "Jul", "Aug"])
covid["change_pct"] = (covid["2020"] / covid["2019"] - 1) * 100
display(covid.round(1))
print("COVID 2020-03..06 vs 2019-03..06: %.1f%%; 2020-03..08 vs 2019: %.1f%%" % (
    (covid["2020"][:4].sum() / covid["2019"][:4].sum() - 1) * 100, (covid["2020"].sum() / covid["2019"].sum() - 1) * 100))

base = ym[ym.index.month.isin(range(2, 11))].groupby(ym.index[ym.index.month.isin(range(2, 11))].year).mean()
ratio = pd.DataFrame({"y": ym, "year": ym.index.year, "month": ym.index.month})
ratio["ratio"] = ratio["y"] / ratio["year"].map(base)
rt = ratio.pivot(index="year", columns="month", values="ratio")
rows = []
for yr, mo in [(2022, 11), (2022, 12), (2023, 1), (2023, 12), (2024, 1), (2024, 12), (2025, 1), (2025, 12), (2026, 1)]:
    refs = [r for r in [2019, 2021, 2023, 2024, 2025, 2026] if r != yr and not (mo in (11, 12) and r == 2022)
            and not (mo == 1 and r == 2023) and not pd.isna(rt.loc[r, mo])]
    exp = rt.loc[refs, mo].mean()
    act = rt.loc[yr, mo]
    rows.append({"month": f"{yr}-{mo:02d}", "actual_ratio": act, "expected_ratio": exp, "uplift_pct": (act / exp - 1) * 100,
                 "extra_units": (act - exp) * base[yr], "reference_years": ",".join(map(str, refs))})
prebuy = pd.DataFrame(rows).set_index("month")
display(prebuy.round(3))

annual = cm.groupby(cm["Date"].dt.year).agg(months=("Date", "nunique"), Units_Sold=("Units_Sold", "sum"), y=("y", "sum"),
                                            cells=("y", "size"), known=("y", "count"))
annual["coverage_pct"] = annual["known"] / annual["cells"] * 100
annual["y_scaled"] = annual["y"] / (annual["known"] / annual["cells"])
annual["YoY_pct"] = annual["y_scaled"].pct_change() * 100
jan_oct = mt.loc[mt.index.month <= 10, "y_scaled"].groupby(mt.index[mt.index.month <= 10].year).sum()
annual.loc[2026, "YoY_pct"] = (jan_oct[2026] / jan_oct[2025] - 1) * 100
annual.index.name = "Year"
display(annual.drop(columns=["cells", "known"]).round(1))
print("2026 YoY compares Jan..Oct 2026 with Jan..Oct 2025.")
''')
concl("concl_q1")

# ---------------------------------------------------------------------------
code("season_region", """
Month-of-year index per region. Region totals of `y` are scaled for coverage, then divided by a centred 2x12 moving average (13 months, half weight at both ends) to remove trend and level. The ratios are averaged per calendar month over 2021-03 to 2026-04 (the moving-average window never touches the COVID months 2020-03 to 2020-08), leaving out the pre-buy months 2022-11 to 2023-01, and normalised to mean 1. An index of 0.90 means that month is 10% below an average month. MEA starts in 2022-01, so its ratios start in 2022-07.
""", r'''
W13 = np.r_[0.5, np.ones(11), 0.5] / 12
EXCL = pd.to_datetime(["2022-11-01", "2022-12-01", "2023-01-01"])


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


rr = ratio_to_ma(cm, ["Region"])
si_region = seasonal_index(rr, ["Region"])
si_region.to_csv(OUT + "seasonal_index_region.csv", index=False, lineterminator="\n")
piv = si_region.pivot(index="Region", columns="Month", values="Index")
fig, ax = plt.subplots(figsize=(13, 4))
sns.heatmap((piv - 1) * 100, annot=True, fmt=".1f", cmap="RdBu", center=0, ax=ax, cbar_kws={"label": "% vs average month"})
ax.set_title("Seasonal index by region (% above or below an average month), 2021-03 to 2026-04")
plt.show()
print("Range of the index per region (max minus min, % points):")
print(((piv.max(axis=1) - piv.min(axis=1)) * 100).round(1).to_string())
''', heading="## 4. Q2 Seasonality by region and holidays")

code("season_family", """
The same index per product family and region, saved for 04_features as a prior. The heatmap shows the family index over all regions, to see whether families share one shape or need their own.
""", r'''
rf = ratio_to_ma(cm, ["Product_Family", "Region"])
si_fam_region = seasonal_index(rf, ["Product_Family", "Region"])
si_fam_region.to_csv(OUT + "seasonal_index_family_region.csv", index=False, lineterminator="\n")
rfa = ratio_to_ma(cm, ["Product_Family"])
si_fam = seasonal_index(rfa, ["Product_Family"])
pf = si_fam.pivot(index="Product_Family", columns="Month", values="Index")
fig, ax = plt.subplots(figsize=(13, 4))
sns.heatmap((pf - 1) * 100, annot=True, fmt=".1f", cmap="RdBu", center=0, ax=ax, cbar_kws={"label": "% vs average month"})
ax.set_title("Seasonal index by product family, all regions")
plt.show()
print("Family-region index rows:", len(si_fam_region), "| family-region pairs:",
      si_fam_region[["Product_Family", "Region"]].drop_duplicates().shape[0])
spread = si_fam_region.groupby(["Region", "Month"])["Index"].std().unstack()
print("Spread of the index across families (std, % points), mean per region:")
print((spread.mean(axis=1) * 100).round(1).to_string())
''')

code("holidays", """
Check each holiday from `events_monthly` (Event_Type Holiday) against the detrended ratio of its region: Lunar New Year (Asia Pacific), Ramadan (Middle East & Africa), the North America July retooling and the Europe August shutdown. For each holiday the table gives the mean ratio in months the holiday touches, against the region's other months, and the correlation of the ratio with `Share_Of_Month_Active` over all months of that region. A control row checks July and August in the regions without those shutdowns. The next two tables list the ratio and holiday share month by month for Lunar New Year (Asia Pacific, January and February) and Ramadan (MEA, January to May), and the chart follows Ramadan, whose dates move about 11 days earlier each year.
""", r'''
HOL = {"Asia Pacific": "Lunar New Year", "Middle East & Africa": "Ramadan", "North America": "NA July retooling", "Europe": "EU August shutdown"}
hol = ev_month[ev_month["Event_Type"] == "Holiday"].groupby(["Scope_Region", "Date"])["Share_Of_Month_Active"].sum().rename("share")
rr2 = rr.merge(hol, left_on=["Region", "Date"], right_index=True, how="left").fillna({"share": 0})
rr2 = rr2[(rr2["Date"] >= "2021-03-01") & ~rr2["Date"].isin(EXCL) & rr2["ratio"].notna()]
rows = []
for reg, name in HOL.items():
    d = rr2[rr2["Region"] == reg]
    h = d["share"] > 0
    rows.append({"Region": reg, "Holiday": name, "holiday_months": int(h.sum()),
                 "ratio_holiday": d.loc[h, "ratio"].mean(), "ratio_other": d.loc[~h, "ratio"].mean(),
                 "dip_pct": (d.loc[h, "ratio"].mean() / d.loc[~h, "ratio"].mean() - 1) * 100,
                 "corr_ratio_share": d["ratio"].corr(d["share"])})
for reg, mo, name in [("North America", 7, "July outside North America"), ("Europe", 8, "August outside Europe")]:
    d = rr2[rr2["Region"] != reg]
    h = d["Date"].dt.month == mo
    rows.append({"Region": "control", "Holiday": name, "holiday_months": int(h.sum()), "ratio_holiday": d.loc[h, "ratio"].mean(),
                 "ratio_other": d.loc[~h, "ratio"].mean(), "dip_pct": (d.loc[h, "ratio"].mean() / d.loc[~h, "ratio"].mean() - 1) * 100,
                 "corr_ratio_share": np.nan})
hol_tab = pd.DataFrame(rows).set_index("Region")
display(hol_tab.round(3))


def year_month_table(reg, months):
    t = rr2[(rr2["Region"] == reg) & rr2["Date"].dt.month.isin(months)].copy()
    t["Year"], t["Month"] = t["Date"].dt.year, t["Date"].dt.month
    return t.pivot(index="Year", columns="Month", values="ratio").round(3).add_prefix("ratio_m") \
        .join(t.pivot(index="Year", columns="Month", values="share").round(2).add_prefix("share_m"))


print("Lunar New Year, Asia Pacific (2023-01 is left out as a pre-buy month):")
display(year_month_table("Asia Pacific", [1, 2, 3]))
print("Ramadan, Middle East & Africa:")
display(year_month_table("Middle East & Africa", [1, 2, 3, 4, 5]))

d = rr2[rr2["Region"] == "Middle East & Africa"]
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
sc = axes[0].scatter(d["share"], d["ratio"], c=d["Date"].dt.month, cmap="tab20", s=35)
b, a = np.polyfit(d["share"], d["ratio"], 1)
xs = np.linspace(0, 1, 10)
axes[0].plot(xs, a + b * xs, color="black", lw=1)
axes[0].set_xlabel("Ramadan share of month active")
axes[0].set_ylabel("Detrended ratio (MEA)")
axes[0].set_title("MEA: ratio vs Ramadan share (colour = calendar month)")
plt.colorbar(sc, ax=axes[0], label="Calendar month")
a1 = rr[rr["Region"] == "Middle East & Africa"].set_index("Date")
axes[1].plot(a1.index, a1["ratio"], marker=".", lw=1)
for _, r in hol.loc["Middle East & Africa"].reset_index().iterrows():
    axes[1].axvspan(r["Date"] - pd.Timedelta(days=15), r["Date"] + pd.Timedelta(days=15), color="green", alpha=0.25 * r["share"] + 0.05)
axes[1].axhline(1, color="black", lw=0.5)
axes[1].set_title("MEA detrended ratio over time (green = Ramadan months, darker = larger share)")
plt.show()
''')
concl("concl_q2")

# ---------------------------------------------------------------------------
code("intermittency", """
Demand pattern per (SKU_ID, Region) series, on known cells of `y` from the first month with positive demand to the series' last month. `ADI` is the number of months divided by the number of months with demand (1.0 = every month), `CV2` is the squared coefficient of variation of the non-zero sizes (population std). The Syntetos-Boylan classes use the cut-offs ADI 1.32 and CV2 0.49: smooth (frequent, stable), erratic (frequent, variable sizes), intermittent (gaps, stable sizes), lumpy (gaps and variable sizes). `Order_Cycle` is the modal gap in months between non-zero months, and `Months_Since_Last_Order` counts months from the last positive month to 2026-10.
""", r'''
span = cm[yk].copy()
first_pos = span[span["y"] > 0].groupby(SERIES)["mi"].min().rename("first_pos_mi")
span = span.merge(first_pos, left_on=SERIES, right_index=True, how="inner")
span = span[span["mi"] >= span["first_pos_mi"]]


def series_stats(d):
    yv = d["y"].to_numpy()
    nz = yv[yv > 0]
    mis = d.loc[d["y"] > 0, "mi"].to_numpy()
    n = len(yv)
    return pd.Series({"n_months": n, "n_demand_months": len(nz), "zero_share": 1 - len(nz) / n, "ADI": n / len(nz),
                      "CV2": (nz.std() / nz.mean()) ** 2, "Order_Cycle": modal_gap(mis),
                      "Months_Since_Last_Order": LAST_MI - mis.max(), "Total_Demand": yv.sum(),
                      "Last12_Demand": d.loc[d["Date"] >= "2025-11-01", "y"].sum()})


inter = span.groupby(SERIES)[["y", "mi", "Date"]].apply(series_stats).reset_index()
inter["SB_Class"] = np.select(
    [(inter["ADI"] < 1.32) & (inter["CV2"] < 0.49), (inter["ADI"] < 1.32), (inter["CV2"] < 0.49)],
    ["smooth", "erratic", "intermittent"], "lumpy")
inter = inter.merge(cm.groupby(SERIES)["Product_Family"].first(), left_on=SERIES, right_index=True)
inter["In_Test"] = pd.MultiIndex.from_frame(inter[SERIES]).isin(pd.MultiIndex.from_frame(test_series))
inter["Order_Cycle"] = inter["Order_Cycle"].fillna(0).astype(int)
inter = inter[["SKU_ID", "Region", "Product_Family", "n_months", "n_demand_months", "zero_share", "ADI", "CV2", "SB_Class",
               "Order_Cycle", "Months_Since_Last_Order", "Total_Demand", "Last12_Demand", "In_Test"]]
inter.to_csv(OUT + "intermittency_by_series.csv", index=False, lineterminator="\n")
print("Series classified:", len(inter), "of", len(hist_series), "| series with a single demand month:",
      int((inter["n_demand_months"] == 1).sum()))
print("Order_Cycle (modal gap, months):", inter["Order_Cycle"].value_counts().sort_index().to_dict())
print("Months_Since_Last_Order at 2026-10:", inter["Months_Since_Last_Order"].describe()[["mean", "50%", "max"]].round(1).to_dict())
dormant = inter["Months_Since_Last_Order"] >= 6
print(f"Series with no order in the last 6 months or more: {int(dormant.sum())} (in test: {int((dormant & inter['In_Test']).sum())})")
display(inter.groupby("SB_Class")[["ADI", "CV2", "zero_share", "n_months"]].median().round(3))
''', heading="## 5. Q3 Intermittency and order cycles")

code("intermittency_charts", """
Left: ADI against CV2 per series on log axes, with the two cut-off lines. Right: the share of series and the share of demand volume per class. The volume share matters most, because WAPE weights each series by its volume.
""", r'''
COLORS = {"smooth": "tab:green", "erratic": "tab:orange", "intermittent": "tab:blue", "lumpy": "tab:red"}
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
for cls, c in COLORS.items():
    d = inter[inter["SB_Class"] == cls]
    axes[0].scatter(d["ADI"], d["CV2"].clip(lower=1e-3), s=6, alpha=0.5, color=c, label=f"{cls} ({len(d)})")
axes[0].axvline(1.32, color="black", ls="--", lw=1)
axes[0].axhline(0.49, color="black", ls="--", lw=1)
axes[0].set_xscale("log")
axes[0].set_yscale("log")
axes[0].set_xlabel("ADI (log)")
axes[0].set_ylabel("CV2 (log)")
axes[0].legend()
axes[0].set_title("Syntetos-Boylan classification")
cls_tab = inter.groupby("SB_Class").agg(series=("SKU_ID", "size"), volume=("Total_Demand", "sum"), last12=("Last12_Demand", "sum"))
cls_tab["series_pct"] = cls_tab["series"] / cls_tab["series"].sum() * 100
cls_tab["volume_pct"] = cls_tab["volume"] / cls_tab["volume"].sum() * 100
cls_tab["last12_volume_pct"] = cls_tab["last12"] / cls_tab["last12"].sum() * 100
cls_tab = cls_tab.loc[["smooth", "erratic", "intermittent", "lumpy"]]
cls_tab[["series_pct", "volume_pct", "last12_volume_pct"]].plot.bar(ax=axes[1], rot=0)
axes[1].set_ylabel("%")
axes[1].set_title("Share of series and of demand volume per class")
plt.show()
display(cls_tab.round(1))
im = inter[inter["SB_Class"] == "intermittent"]
bands = {"ADI 1.5": im["ADI"].round(1).eq(1.5), "ADI 2.0": im["ADI"].round(1).eq(2.0), "ADI 2.9 or 3.0": im["ADI"].round(1).isin([2.9, 3.0])}
print("Intermittent series in the vertical ADI bands:", {k: int(v.sum()) for k, v in bands.items()}, "of", len(im),
      "| median CV2 of intermittent series: %.2f" % im["CV2"].median())
''')

code("intermittency_compare", """
Compare the class counts with `problem.md` section 4.2 (computed before cleaning, missing months read as 0), show which classes the test series fall into (the 10 cold-start series have no history), and cross the classes with the order cycle and the family.
""", r'''
pm = pd.Series({"smooth": 1936, "erratic": 360, "intermittent": 689, "lumpy": 98}, name="problem_md")
cmp = pd.concat([pm, inter["SB_Class"].value_counts().rename("this_run")], axis=1)
cmp["difference"] = cmp["this_run"] - cmp["problem_md"]
display(cmp)
ts = test_series.merge(inter[SERIES + ["SB_Class"]], on=SERIES, how="left").fillna({"SB_Class": "no_history"})
test_rows = test.merge(ts, on=SERIES)
display(pd.concat([ts["SB_Class"].value_counts().rename("test_series"),
                   test_rows["SB_Class"].value_counts().rename("test_rows")], axis=1))
print("History series not in test:", int((~inter["In_Test"]).sum()))
display(pd.crosstab(inter["SB_Class"], inter["Order_Cycle"].clip(upper=4).replace({4: "4+"}), margins=True))
display(pd.crosstab(inter["Product_Family"], inter["SB_Class"], normalize="index").mul(100).round(1))
''')
concl("concl_q3")

# ---------------------------------------------------------------------------
code("powertrain", """
Annual demand by `Powertrain_Application` (EV, ICE, Universal), with growth, the number of active SKUs (SKUs with any positive demand that year) and units per active SKU. `Units` is scaled for coverage like the monthly totals: in each month and group the known total is divided by the share of known cells, then the months are summed. `Units_Known` and `Coverage_pct` show the unscaled total and the share of known cells. Splitting volume into SKU count and volume per SKU shows whether EV grows because existing SKUs sell more or because new SKUs launch. The right chart shows the annual mean of `EV_Adoption_Index` including 2027 and 2028 from the macro file. 2026 covers January to October only, so its growth rate compares January to October of both years.
""", r'''
cm["Year"] = cm["Date"].dt.year


def scaled_units(keys):
    """Coverage-scaled annual units per group: the known total of each month and group divided by its known-cell share."""
    g = cm.groupby(keys + ["Date"]).agg(cells=("y", "size"), known=("y", "count"), Units_Known=("y", "sum")).reset_index()
    g["Units"] = np.where(g["known"] > 0, g["Units_Known"] * g["cells"] / g["known"].clip(lower=1), 0.0)
    return g


ptm = scaled_units(["Year", "Powertrain_Application"])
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
display(pt.pivot(index="Year", columns="Powertrain_Application", values=["Units", "Coverage_pct", "Share_pct", "YoY_pct", "Active_SKUs", "Units_per_SKU"]).round(1))
ev_idx = macro.groupby(macro["Date"].dt.year)["EV_Adoption_Index"].mean()
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
pt_w.plot(ax=axes[0], marker="o")
axes[0].set_title("Annual demand by powertrain (2026 = Jan to Oct)")
axes[0].set_ylabel("Units")
ev_idx.plot(ax=axes[1], marker="o", color="tab:green")
axes[1].axvspan(2026.5, 2028.2, color="grey", alpha=0.2, label="forecast window")
axes[1].set_title("EV_Adoption_Index, annual mean (2028 = Jan to May)")
axes[1].legend()
plt.show()
print("EV_Adoption_Index annual mean:", ev_idx.round(1).to_dict())
''', heading="## 6. Q4 EV vs ICE")

code("powertrain_family", """
The same split by product family, to see where the EV growth and the ICE decline sit, with the same coverage scaling. The table compares 2019 and 2023 with 2025 (the last full year) and gives the compound annual growth rate over 2019 to 2025 and over 2023 to 2025, plus the January to October 2026 growth, because a trend term should follow the recent rate rather than the long one. The trend table is saved for 04_features and the dashboard (`Product_Family = All` holds the overall rows).
""", r'''
pfm = scaled_units(["Year", "Product_Family", "Powertrain_Application"])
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
comp = pf.pivot_table(index=["Product_Family", "Powertrain_Application"], columns="Year", values="Units")[[2019, 2023, 2025]]
comp["CAGR_2019_2025_pct"] = ((comp[2025] / comp[2019]) ** (1 / 6) - 1) * 100
comp["CAGR_2023_2025_pct"] = ((comp[2025] / comp[2023]) ** (1 / 2) - 1) * 100
jof = pfm[pfm["Date"].dt.month <= 10].groupby(G3)["Units"].sum().unstack("Year")
comp["YoY_JanOct_2026_pct"] = (jof[2026] / jof[2025] - 1).reindex(comp.index) * 100
display(comp.round(1))
ice = pt[pt["Powertrain_Application"] == "ICE"].set_index("Year")
print("Total ICE units (coverage-scaled):", ice["Units"].round(0).astype(int).to_dict(),
      "| CAGR 2023 to 2025: %.1f%% | Jan to Oct 2026 vs 2025: %+.1f%%" % (
          ((ice.loc[2025, "Units"] / ice.loc[2023, "Units"]) ** 0.5 - 1) * 100, ice.loc[2026, "YoY_pct"]))
trend = pd.concat([pt.assign(Product_Family="All"), pf], ignore_index=True)[
    ["Year", "Product_Family", "Powertrain_Application", "Units", "Units_Known", "Coverage_pct", "YoY_pct", "Active_SKUs", "Units_per_SKU"]]
trend["Year_Complete"] = trend["Year"] < 2026
trend.to_csv(OUT + "powertrain_trend.csv", index=False, lineterminator="\n")
print("powertrain_trend.csv rows:", len(trend))
''')
concl("concl_q4")

# ---------------------------------------------------------------------------
code("macro_prep", """
Prepare the series for the lead/lag test. Raw levels share trends (demand grows, EV adoption grows), which makes raw correlations look strong for any pair; both sides are therefore turned into year-on-year changes. Demand growth per family is like-for-like: for each month, the log ratio of `y` to its value 12 months earlier, summed over series that have known `y` in both months. This removes the MEA entry, launches and unknown cells from the growth rate. Indicators use the 12-month difference, except `Auto_Production_YoY_Pct`, which is already a year-on-year rate and is used as it is.
""", r'''
cm["y_lag12"] = cm.groupby(SERIES)["y"].shift(12)
pair = cm["y"].notna() & cm["y_lag12"].notna()
lfl = cm[pair].groupby(["Product_Family", "Date"]).agg(cur=("y", "sum"), base=("y_lag12", "sum"))
dem = np.log(lfl["cur"] / lfl["base"]).unstack("Product_Family")
IND = ["ISM_Manufacturing_PMI", "Auto_Production_YoY_Pct", "Vehicle_Inventory_Days", "Raw_Material_Cost_Index",
       "New_Vehicle_Orders_Index", "Industrial_Util_Rate_Pct", "Fuel_Price_Index", "EV_Adoption_Index"]
mx = macro.set_index("Date")[IND]
X = mx.diff(12)
X["Auto_Production_YoY_Pct"] = mx["Auto_Production_YoY_Pct"]
print("Demand growth months:", dem.index.min().date(), "to", dem.index.max().date(), f"({len(dem)} months, {dem.shape[1]} families)")
print("Indicator change months:", X.dropna().index.min().date(), "to", X.index.max().date())
print("Lowest and highest demand growth per family (log change x 100):")
display(pd.DataFrame({"min": dem.min() * 100, "min_month": dem.idxmin().dt.strftime("%Y-%m"),
                      "max": dem.max() * 100, "max_month": dem.idxmax().dt.strftime("%Y-%m")}).round(1))
fig, ax = plt.subplots(figsize=(14, 4))
(dem * 100).plot(ax=ax, lw=1)
ax.axvspan(pd.Timestamp("2020-01-01"), pd.Timestamp("2021-06-01"), color="grey", alpha=0.2, label="COVID shock and rebound")
ax.axhline(0, color="black", lw=0.5)
ax.set_ylabel("Like-for-like YoY log change (%)")
ax.set_title("Demand growth per family")
ax.legend(fontsize=7, ncol=4)
plt.show()
''', heading="## 7. Q5 Macro lead and lag")

code("macro_xcorr", """
Cross-correlation `corr(demand_growth_t, indicator_change_{t-k})` for lags k = 0 to 6 months, per family and indicator, on four windows: the full period, excluding 2020-01 to 2021-06 (COVID shock and rebound), and two windows after the shock to check stability: 2021-07 to 2022-12 (18 months, the post-COVID part of 2019 to 2022, because demand growth only starts in 2020-01 and 2020-01 to 2021-06 is the shock itself) and 2023 to 2026. With n months, a correlation above roughly 2/sqrt(n) in absolute value is unlikely to be noise (about 5% level, ignoring autocorrelation, so it is a lenient bar).
""", r'''
WIN = {"Full": lambda i: np.ones(len(i), bool),
       "ExCOVID": lambda i: ~((i >= "2020-01-01") & (i <= "2021-06-01")),
       "2021H2_2022": lambda i: (i >= "2021-07-01") & (i <= "2022-12-01"),
       "2023_2026": lambda i: i >= "2023-01-01"}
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
xc = xc[["Product_Family", "Indicator", "Lag", "Corr_Full", "Corr_ExCOVID", "Corr_2021H2_2022", "Corr_2023_2026",
         "N_Full", "N_ExCOVID", "N_2021H2_2022", "N_2023_2026"]]
xc.to_csv(OUT + "macro_lag_correlations.csv", index=False, lineterminator="\n")
print("Rows:", len(xc), "| N_Full range:", xc["N_Full"].min(), "to", xc["N_Full"].max(),
      "| N_ExCOVID range:", xc["N_ExCOVID"].min(), "to", xc["N_ExCOVID"].max())
print("Thresholds 2/sqrt(n): full %.3f, ex-COVID %.3f" % (2 / np.sqrt(xc["N_Full"].min()), 2 / np.sqrt(xc["N_ExCOVID"].min())),
      "| N_2021H2_2022 range:", xc["N_2021H2_2022"].min(), "to", xc["N_2021H2_2022"].max(),
      "| N_2023_2026 range:", xc["N_2023_2026"].min(), "to", xc["N_2023_2026"].max())
print("Mean |corr| by indicator (all families and lags):")
display(xc.groupby("Indicator")[["Corr_Full", "Corr_ExCOVID", "Corr_2021H2_2022", "Corr_2023_2026"]].agg(lambda s: s.abs().mean()).round(3))
''')

code("macro_best", """
For each family and indicator, pick the lag with the largest absolute correlation, once on the full period and once without COVID. A pair "survives" when the ex-COVID correlation at its best lag is beyond 2/sqrt(n), has the same sign in the full period and in both stability windows (2021-07 to 2022-12 and 2023 to 2026) at that lag, and reaches at least 0.3 in absolute value in each of the two windows (`Min_Abs_Windows`). The sign test alone would let through pairs whose recent correlation is close to 0. The heatmaps show the best-lag correlation with the lag in the label.
""", r'''
def best(df, col):
    i = df.groupby(["Product_Family", "Indicator"])[col].apply(lambda s: s.abs().idxmax())
    return df.loc[i.values]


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
mb.to_csv(OUT + "macro_best_lag.csv", index=False, lineterminator="\n")
fig, axes = plt.subplots(1, 2, figsize=(18, 5))
for ax, (corr, lag, title) in zip(axes, [("Corr_Full", "Best_Lag_Full", "Full period"),
                                         ("Corr_ExCOVID", "Best_Lag_ExCOVID", "Excluding 2020-01 to 2021-06")]):
    v = mb.pivot(index="Product_Family", columns="Indicator", values=corr)[IND]
    lab = mb.assign(t=mb[corr].round(2).astype(str) + "\nlag " + mb[lag].astype(str)).pivot(
        index="Product_Family", columns="Indicator", values="t")[IND]
    sns.heatmap(v, annot=lab, fmt="", cmap="RdBu", center=0, vmin=-1, vmax=1, ax=ax, annot_kws={"fontsize": 7})
    ax.set_title(f"Best-lag correlation, {title}")
    ax.set_xticklabels([c.replace("_", " ") for c in IND], rotation=40, ha="right", fontsize=8)
plt.tight_layout()
plt.show()
print("Pairs significant ex-COVID:", int(mb["Significant_ExCOVID"].sum()), "of", len(mb),
      "| also same sign in full period and both windows:", int((mb["Significant_ExCOVID"] & mb["Same_Sign_Halves"]).sum()),
      "| surviving (also |corr| >= 0.3 in both windows):", int(mb["Survives"].sum()))
dropped = mb[mb["Significant_ExCOVID"] & mb["Same_Sign_Halves"] & ~mb["Survives"]]
print("Dropped by the 0.3 floor:")
display(dropped[["Product_Family", "Indicator", "Best_Lag_ExCOVID", "Corr_ExCOVID", "Corr_2021H2_2022", "Corr_2023_2026"]].round(3))
print("Best ex-COVID lag of surviving pairs:", mb.loc[mb["Survives"], "Best_Lag_ExCOVID"].value_counts().sort_index().to_dict())
display(mb[mb["Survives"]].sort_values("Corr_ExCOVID", key=abs, ascending=False)[
    ["Product_Family", "Indicator", "Best_Lag_ExCOVID", "Corr_ExCOVID", "Corr_Full_Same_Lag", "Corr_2021H2_2022", "Corr_2023_2026"]].round(3))
top = mb[mb["Survives"]].sort_values("Corr_ExCOVID", key=abs, ascending=False).groupby("Product_Family").head(1)
print("Strongest surviving pair per family:")
display(top[["Product_Family", "Indicator", "Best_Lag_ExCOVID", "Corr_ExCOVID"]].set_index("Product_Family").round(3))
''')
concl("concl_q5")

# ---------------------------------------------------------------------------
code("stockout_totals", """
How much demand did supply limits hide? Totals from `stockouts_clean` by year, by reason and by family (SKU prefix), the monthly requested against shipped units, and lost units as a share of all demand `y` in the history.
""", r'''
stock["Year"] = stock["Date"].dt.year
stock = stock.merge(sku[["SKU_ID", "Product_Family"]], on="SKU_ID", how="left")
U = ["Requested_Units", "Carried_In_Units", "Shipped_Units", "Backordered_Units", "Lost_Units"]
by_year = stock.groupby("Year")[U].sum()
by_year["rows"] = stock.groupby("Year").size()
display(by_year)
display(stock.groupby("Reason")[U].sum().sort_values("Lost_Units", ascending=False))
display(stock.groupby("Product_Family")[U].sum().sort_values("Lost_Units", ascending=False))
sm = stock.groupby("Date")[["Requested_Units", "Shipped_Units", "Lost_Units"]].sum()
fig, ax = plt.subplots(figsize=(14, 4))
sm.plot(ax=ax)
ax.set_title("Stockout file: requested vs shipped units per month")
ax.set_ylabel("Units")
plt.show()
tot_y = cm["y"].sum()
print(f"Lost units {stock['Lost_Units'].sum():,} = {stock['Lost_Units'].sum() / tot_y * 100:.2f}% of all demand y ({tot_y:,.0f}); "
      f"requested minus shipped {stock['Requested_Units'].sum() - stock['Shipped_Units'].sum():,}")
''', heading="## 8. Q6 Demand hidden by stockouts")

code("demand_vs_sold", """
In `clean_monthly`, how much does unconstrained demand add over shipped units, by year and by flag? Only cells where both values are known are compared.
""", r'''
both = cm["Units_Sold"].notna() & cm["Units_Demand"].notna()
dv = cm[both].groupby("Year").agg(Units_Sold=("Units_Sold", "sum"), Units_Demand=("Units_Demand", "sum"))
dv["difference"] = dv["Units_Demand"] - dv["Units_Sold"]
dv["difference_pct"] = dv["difference"] / dv["Units_Sold"] * 100
display(dv.round(2))
print(f"All years: demand minus sold = {dv['difference'].sum():,.0f} units ({dv['difference'].sum() / dv['Units_Sold'].sum() * 100:.2f}%)")
for flag in ["Is_Stockout", "Backorder_Adjusted"]:
    m = both & cm[flag]
    print(f"{flag}: {int(m.sum()):,} cells, demand minus sold {(cm.loc[m, 'Units_Demand'] - cm.loc[m, 'Units_Sold']).sum():,.0f}")
''')

code("possible_constraint", """
The 1,925 `Possible_Constraint` cells are Electrical Assemblies months in the chip shortage that the stockout file does not list, so their demand equals shipped units and is probably too low. Two estimates of how low. (1) In the listed semiconductor rows, requested units divided by shipped units. (2) For each series with such cells, the mean `y` on those cells against the series' own level before the shortage (2020-09 to 2021-02) and after it (2022-10 to 2023-03). The same comparison on the listed stockout cells of the same series, whose demand is already the requested units, shows what an unconstrained month looks like against the same reference.
""", r'''
semi = stock[stock["Reason"] == "Semiconductor allocation"]
print(f"Listed semiconductor rows: {len(semi):,}; requested / shipped = {semi['Requested_Units'].sum() / semi['Shipped_Units'].sum():.3f}; "
      f"requested / (shipped + backordered) = {semi['Requested_Units'].sum() / (semi['Shipped_Units'] + semi['Backordered_Units']).sum():.3f}")
pc = cm["Possible_Constraint"]
pcs = cm.loc[pc, SERIES].drop_duplicates()
d = cm.merge(pcs, on=SERIES)
win = d["Date"].between("2021-03-01", "2022-09-01")
ref = d[d["Date"].between("2020-09-01", "2021-02-01") | d["Date"].between("2022-10-01", "2023-03-01")]
lvl = pd.DataFrame({
    "pc_mean": d[d["Possible_Constraint"]].groupby(SERIES)["y"].mean(),
    "pc_cells": d[d["Possible_Constraint"]].groupby(SERIES).size(),
    "stockout_mean": d[win & d["Is_Stockout"]].groupby(SERIES)["y"].mean(),
    "pre": d[d["Date"].between("2020-09-01", "2021-02-01")].groupby(SERIES)["y"].mean(),
    "post": d[d["Date"].between("2022-10-01", "2023-03-01")].groupby(SERIES)["y"].mean(),
    "ref_mean": ref.groupby(SERIES)["y"].mean(),
})
lvl["pc_ratio"] = lvl["pc_mean"] / lvl["ref_mean"]
lvl["stockout_ratio"] = lvl["stockout_mean"] / lvl["ref_mean"]
ok = lvl["ref_mean"] > 0
print(f"Series with Possible_Constraint cells: {len(lvl):,} ({int(lvl['pc_cells'].sum()):,} cells); with a positive reference level: {int(ok.sum()):,}")
print("Median ratio to the series' pre/post level: Possible_Constraint cells %.3f, listed stockout cells %.3f" % (
    lvl.loc[ok, "pc_ratio"].median(), lvl.loc[ok, "stockout_ratio"].median()))
agg_pc = (lvl.loc[ok, "pc_mean"] * lvl.loc[ok, "pc_cells"]).sum() / (lvl.loc[ok, "ref_mean"] * lvl.loc[ok, "pc_cells"]).sum()
print("Volume-weighted: Possible_Constraint units / reference units = %.3f, so the implied uplift is %.1f%% (%.0f units)" % (
    agg_pc, (1 / agg_pc - 1) * 100, (lvl.loc[ok, "ref_mean"] * lvl.loc[ok, "pc_cells"]).sum() - (lvl.loc[ok, "pc_mean"] * lvl.loc[ok, "pc_cells"]).sum()))
so = d[win & d["Is_Stockout"]]
so = so.merge(lvl["ref_mean"], left_on=SERIES, right_index=True)
agg_so = so["y"].sum() / so["ref_mean"].sum()
print("Volume-weighted: listed stockout units / reference units = %.3f; uplift if Possible_Constraint cells were like listed cells: %.1f%%" % (
    agg_so, (agg_so / agg_pc - 1) * 100))
display(lvl[["pc_ratio", "stockout_ratio"]].describe().round(3))
''')

code("backorders_2026_10", """
Back-orders from 2026-10 ship in 2026-11, the first forecast month. They could not be removed from a history month because 2026-11 is not in the history. List them.
""", r'''
bo = stock[(stock["Date"] == LAST_MONTH) & (stock["Backordered_Units"] > 0)][
    ["SKU_ID", "Region", "Requested_Units", "Shipped_Units", "Backordered_Units", "Lost_Units", "Reason"]]
display(bo.reset_index(drop=True))
print("Rows:", len(bo), "| back-ordered units:", int(bo["Backordered_Units"].sum()),
      "| in test 2026-11:", len(bo.merge(test[test["Date"] == "2026-11-01"], on=SERIES)))
''')
concl("concl_q6")

# ---------------------------------------------------------------------------
code("launch_pairs", """
Launch curves from `Replaces_SKU`. For the 6 historical pairs, demand is summed over regions per SKU and month and placed on months relative to the successor's `Launch_Date`. The predecessor's level is its mean monthly demand in the 12 months before the successor's launch, which is also the level known at forecast time for the planned launches. The table gives the months both SKUs sell, the successor's first 12 months against that level, the month when the successor's 3-month mean first reaches 90% of its months 13 to 24 level (plateau), and how far the successor's regions and region-customer pairs match the predecessor's.
""", r'''
pairs = sku[sku["Replaces_SKU"].notna()][["SKU_ID", "Replaces_SKU", "Launch_Date"]].rename(columns={"SKU_ID": "succ", "Replaces_SKU": "pred"})
pairs = pairs.merge(sku[["SKU_ID", "EOL_Date"]].rename(columns={"SKU_ID": "pred", "EOL_Date": "pred_EOL"}), on="pred")
hist_skus = set(cm["SKU_ID"])
hist_pairs = pairs[pairs["succ"].isin(hist_skus)].sort_values("succ").reset_index(drop=True)
sm_sku = cm[yk].groupby(["SKU_ID", "Date"])["y"].sum()
last_cust = cm.sort_values("Date").groupby(SERIES)[["Customer_Name", "Sales_Channel"]].last().reset_index()
rows, curves = [], []
for p in hist_pairs.itertuples():
    L = p.Launch_Date
    s, q = sm_sku.loc[p.succ], sm_sku.loc[p.pred]
    lvl = q[(q.index >= L - pd.DateOffset(months=12)) & (q.index < L)].mean()
    rel = lambda ser: ((ser.index.year - L.year) * 12 + ser.index.month - L.month)
    sr = pd.Series(s.to_numpy(), index=rel(s))
    qr = pd.Series(q.to_numpy(), index=rel(q))
    first12 = sr.reindex(range(0, 12)).mean()
    plateau_lvl = sr.reindex(range(12, 24)).mean()
    r3 = sr.reindex(range(0, 36)).rolling(3, min_periods=3).mean()
    hit = r3[r3 >= 0.9 * plateau_lvl]
    both_sell = (s.reindex(q.index).fillna(0) > 0) & (q > 0)
    rs = set(cm.loc[cm["SKU_ID"] == p.succ, "Region"]); rq = set(cm.loc[cm["SKU_ID"] == p.pred, "Region"])
    cs = set(map(tuple, last_cust.loc[last_cust["SKU_ID"] == p.succ, ["Region", "Customer_Name"]].to_numpy()))
    cq = set(map(tuple, cm.loc[cm["SKU_ID"] == p.pred, ["Region", "Customer_Name"]].dropna().drop_duplicates().to_numpy()))
    name = f"{p.pred}->{p.succ}"
    rows.append({"pair": name, "launch": L.date(), "pred_EOL": p.pred_EOL.date(), "first_sale": s[s > 0].index.min().date(),
                 "overlap_months": int(both_sell.sum()), "pred_level_12m": lvl, "succ_first12_mean": first12,
                 "first12_ratio": first12 / lvl, "months13_24_ratio": plateau_lvl / lvl,
                 "plateau_month": int(hit.index.min()) + 1 if len(hit) else np.nan,
                 "succ_regions": len(rs), "regions_shared": len(rs & rq), "region_customer_shared_pct": len(cs & cq) / len(cs) * 100})
    for k in range(-24, 37):
        su, pu = sr.get(k, np.nan), qr.get(k, np.nan)
        curves.append({"pair": name, "months_since_launch": k, "successor_units": su, "predecessor_units": pu,
                       "predecessor_level": lvl, "normalised": su / lvl if pd.notna(su) else np.nan})
lp = pd.DataFrame(rows).set_index("pair")
display(lp.round(3))
launch_curves = pd.DataFrame(curves)
launch_curves.to_csv(OUT + "launch_curves.csv", index=False, lineterminator="\n")
print("launch_curves.csv rows:", len(launch_curves))
fig, axes = plt.subplots(2, 3, figsize=(16, 7), sharex=True)
for ax, (name, g) in zip(axes.ravel(), launch_curves.groupby("pair")):
    ax.plot(g["months_since_launch"], g["predecessor_units"], label="predecessor")
    ax.plot(g["months_since_launch"], g["successor_units"], label="successor")
    ax.axvline(0, color="black", lw=0.6)
    ax.set_title(name, fontsize=10)
axes[0, 0].legend()
fig.suptitle("SKU-level monthly demand around the successor launch (month 0)")
plt.tight_layout()
plt.show()
''', heading="## 9. Q7 Launch curves from Replaces_SKU")

code("launch_ramp", """
The successor curves normalised by the predecessor level, overlaid, with their mean. This average ramp is the input for the cold-start forecast.
""", r'''
nc = launch_curves[launch_curves["months_since_launch"].between(0, 23)].pivot(index="months_since_launch", columns="pair", values="normalised")
ramp = nc.mean(axis=1)
fig, ax = plt.subplots(figsize=(12, 4.5))
nc.plot(ax=ax, alpha=0.5, lw=1)
ramp.plot(ax=ax, color="black", lw=2.5, label="mean ramp")
ax.axhline(1, color="grey", ls="--", lw=0.8)
ax.set_xlabel("Months since successor launch")
ax.set_ylabel("Successor units / predecessor level")
ax.set_title("Normalised successor launch curves, first 24 months")
ax.legend(fontsize=8)
plt.show()
print("Mean ramp months 1-3, 4-6, 7-12, 13-24:",
      [round(float(ramp.iloc[a:b].mean()), 3) for a, b in [(0, 3), (3, 6), (6, 12), (12, 24)]])
pn = launch_curves.assign(pred_norm=launch_curves["predecessor_units"] / launch_curves["predecessor_level"])
taper = {f"{a} to {b}": round(float(pn[pn["months_since_launch"].between(a, b)].groupby("pair")["pred_norm"].mean().mean()), 3)
         for a, b in [(-24, -13), (-12, -4), (-3, -1), (0, 3)]}
print("Predecessor units / its level, by months since successor launch (mean over pairs):", taper)
print("Predecessor sales after month 3:", int(pn.loc[pn["months_since_launch"] > 3, "predecessor_units"].fillna(0).gt(0).sum()), "pair-months")
''')

code("planned_launches", """
The 3 planned launches have 10 test series and no history. For each, the table shows the launch date, the predecessor's EOL date and the months from launch to EOL, the predecessor's last-12-month demand (in total and by region), and how many successor test series have the same region, customer and channel as a predecessor series. The second table aligns the cold-start base with the ramp: the ramp is normalised by the predecessor's mean over the 12 months before launch, but at the 2026-10 origin only the 12 months to 2026-10 are known, which lie 5 to 23 months before these launches. The origin level is divided by the historical predecessor ratio (units / launch base, mean over the 6 pairs) over the same months relative to launch, which gives an estimate of the launch base.
""", r'''
plan = pairs[~pairs["succ"].isin(hist_skus)].sort_values("succ")
rows = []
for p in plan.itertuples():
    q = sm_sku.loc[p.pred]
    ts_ = test[test["SKU_ID"] == p.succ]
    tser = ts_[["Region", "Customer_Name", "Sales_Channel"]].drop_duplicates()
    qser = last_cust[last_cust["SKU_ID"] == p.pred]
    m = tser.merge(qser, on=["Region", "Customer_Name", "Sales_Channel"], how="left", indicator=True)
    qreg = cm[(cm["SKU_ID"] == p.pred) & (cm["Date"] >= "2025-11-01")].groupby("Region")["y"].sum()
    rows.append({"successor": p.succ, "predecessor": p.pred, "launch": p.Launch_Date.date(), "pred_EOL": p.pred_EOL.date(),
                 "months_launch_to_EOL": (p.pred_EOL.year - p.Launch_Date.year) * 12 + p.pred_EOL.month - p.Launch_Date.month,
                 "test_series": len(tser), "test_rows": len(ts_), "test_regions": ", ".join(sorted(tser["Region"])),
                 "same_region_customer_channel_as_pred": int((m["_merge"] == "both").sum()),
                 "pred_series": len(qser), "pred_last12_units": q[q.index >= "2025-11-01"].sum(),
                 "pred_last12_by_region": qreg.round(0).astype(int).to_dict()})
planned = pd.DataFrame(rows).set_index("successor")
display(planned)
# Align the base: the ramp is normalised by the predecessor's mean over the 12 months before launch, but at the
# 2026-10 origin only the 12 months to 2026-10 are known. Translate the origin level to the launch base with the
# historical predecessor ratio (units / launch base) over the same months relative to launch.
pn_hist = launch_curves.assign(r=launch_curves["predecessor_units"] / launch_curves["predecessor_level"])
base_rows = []
for p in plan.itertuples():
    L = p.Launch_Date
    rel0 = (LAST_MONTH.year - L.year) * 12 + LAST_MONTH.month - L.month
    a, b = rel0 - 11, rel0
    ratio = pn_hist[pn_hist["months_since_launch"].between(a, b)].groupby("pair")["r"].mean().mean()
    q = sm_sku.loc[p.pred]
    lvl0 = q[q.index >= "2025-11-01"].mean()
    base_rows.append({"successor": p.succ, "origin_window_vs_launch": f"{a} to {b}", "pred_level_origin": lvl0,
                      "hist_pred_ratio_same_window": ratio, "launch_base_estimate": lvl0 / ratio})
cold_base = pd.DataFrame(base_rows).set_index("successor")
display(cold_base.round(3))
pred_after_eol = test.merge(plan[["pred", "pred_EOL"]], left_on="SKU_ID", right_on="pred")
print("Test rows of the predecessors after their EOL month:", int((pred_after_eol["Date"] > pred_after_eol["pred_EOL"]).sum()))
''')
concl("concl_q7")

# ---------------------------------------------------------------------------
code("was_negative", """
(a) `Was_Negative`: 491 cells had negative units and were turned positive with abs() in 02_cleaning. If they are sign errors, the abs value should look like a normal month of the series. Compare each with the series median of positive months (without these cells) and with the mean of its two neighbours, and measure how much volume abs() keeps compared with masking the cells.
""", r'''
wn = cm["Was_Negative"]
med = cm[(cm["y"] > 0) & ~wn].groupby(SERIES)["y"].median().rename("series_median")
w = cm[wn].merge(med, left_on=SERIES, right_index=True, how="left")
w["neigh"] = pd.concat([prev_y[wn], next_y[wn]], axis=1).mean(axis=1).to_numpy()
w["ratio_median"] = w["y"] / w["series_median"]
w["ratio_neigh"] = w["y"] / w["neigh"]
print("Cells:", len(w), "| ratio to series median, quantiles:", w["ratio_median"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(2).to_dict())
print("Share within 0.5x to 2x of the series median: %.1f%%; of the neighbour mean: %.1f%%" % (
    w["ratio_median"].between(0.5, 2).mean() * 100, w["ratio_neigh"].between(0.5, 2).mean() * 100))
print(f"Units kept by abs(): {w['y'].sum():,.0f} = {w['y'].sum() / cm['y'].sum() * 100:.3f}% of all demand; "
      f"series affected: {w[SERIES].drop_duplicates().shape[0]}")
print("By year:", w.groupby("Year").size().to_dict())
''', heading="## 10. Remaining handed-over questions")

code("one_off", """
(b) The `THM-044` Latin America order of 2021-03 (`Is_One_Off_Order`). Size against the series median and maximum of other months, and a plot of the series.
""", r'''
oo = cm[cm["Is_One_Off_Order"]]
print(oo[KEY + ["Units_Sold", "Units_Demand", "Revenue_USD", "Customer_Name"]].to_string(index=False))
s = cm[(cm["SKU_ID"] == oo["SKU_ID"].iloc[0]) & (cm["Region"] == oo["Region"].iloc[0])].set_index("Date")["y"]
other = s.drop(oo["Date"].iloc[0])
print(f"Series median {other[other > 0].median():.1f}, max of other months {other.max():.0f}, "
      f"one-off = {oo['y'].iloc[0] / other[other > 0].median():.1f}x median, "
      f"{oo['y'].iloc[0] / s.sum() * 100:.1f}% of the series' total demand")
fig, ax = plt.subplots(figsize=(13, 3.5))
s.plot(ax=ax, marker=".")
ax.set_yscale("log")
ax.set_title("THM-044 Latin America monthly demand (log scale)")
plt.show()
''')

code("customer_switch", """
(c) Customer switches: series whose `Customer_Name` changes over time. For each, the date of the last switch, the customers before and after, mean demand in the 12 months before and after the switch, and whether the test customer equals the latest one.
""", r'''
cs = cm[cm["Customer_Name"].notna()][SERIES + ["Date", "Customer_Name", "y"]].copy()
cs["prev_cust"] = cs.groupby(SERIES)["Customer_Name"].shift(1)
sw = cs[cs["prev_cust"].notna() & (cs["Customer_Name"] != cs["prev_cust"])]
n_sw = sw.groupby(SERIES).size()
last_sw = sw.groupby(SERIES).last().reset_index()
rows = []
for r in last_sw.itertuples():
    s = cm[(cm["SKU_ID"] == r.SKU_ID) & (cm["Region"] == r.Region)].set_index("Date")["y"]
    before = s[(s.index < r.Date) & (s.index >= r.Date - pd.DateOffset(months=12))].mean()
    after = s[(s.index >= r.Date) & (s.index < r.Date + pd.DateOffset(months=12))].mean()
    tc = test.loc[(test["SKU_ID"] == r.SKU_ID) & (test["Region"] == r.Region), "Customer_Name"].unique()
    rows.append({"SKU_ID": r.SKU_ID, "Region": r.Region, "switches": int(n_sw[(r.SKU_ID, r.Region)]), "last_switch": r.Date.date(),
                 "from": r.prev_cust, "to": r.Customer_Name, "mean_12m_before": before, "mean_12m_after": after,
                 "after_vs_before_pct": (after / before - 1) * 100, "test_customer_is_latest": (len(tc) == 1 and tc[0] == r.Customer_Name) if len(tc) else np.nan})
switch = pd.DataFrame(rows)
display(switch.round(1))
print("Series with a customer switch:", len(switch), "| test customer equals latest:", switch["test_customer_is_latest"].value_counts(dropna=False).to_dict())
print("Median change of the 12-month mean after the switch: %.1f%%" % switch["after_vs_before_pct"].median())
''')

code("cycle_change", """
(d) Order-cycle changes: the modal gap between order months in 2019 to 2022 against 2023 to 2026, for series with at least 4 order months in each period.
""", r'''
pp = cm[cm["y"] > 0][SERIES + ["mi", "Date"]]
c1 = pp[pp["Date"] < "2023-01-01"].groupby(SERIES)["mi"].agg(lambda s: modal_gap(s.to_numpy()) if len(s) >= 4 else np.nan).rename("cycle_2019_2022")
c2 = pp[pp["Date"] >= "2023-01-01"].groupby(SERIES)["mi"].agg(lambda s: modal_gap(s.to_numpy()) if len(s) >= 4 else np.nan).rename("cycle_2023_2026")
cc = pd.concat([c1, c2], axis=1).dropna().astype(int)
cc["changed"] = cc["cycle_2019_2022"] != cc["cycle_2023_2026"]
print("Series compared:", len(cc), "| cycle changed:", int(cc["changed"].sum()), f"({cc['changed'].mean() * 100:.1f}%)")
display(pd.crosstab(cc["cycle_2019_2022"].clip(upper=4), cc["cycle_2023_2026"].clip(upper=4), margins=True))
''')

code("breaks", """
(e) Structural breaks. For each event the before and after level is compared with a control group that the event does not touch, using the scope columns of `events_monthly`. MEA entry (EV-024, 2022-01): the region's monthly demand in its first year against later years. Helios second Indian line (EV-052, from 2025-09): Helios in India against Helios elsewhere and other customers in India, 12 months before vs from 2025-09. Nexon strike (EV-038, 2023-10 to 2023-11) and Red Sea disruption (EV-039, Export channel, 2024-01 to 2024-03): event months against the 3 months before and after, for the scope and for a control.
""", r'''
def lvl(mask, a, b):
    return cm[mask & cm["Date"].between(a, b)].groupby("Date")["y"].sum().mean()


mea = cm[cm["Region"] == "Middle East & Africa"].groupby("Date")["y"].sum()
print("MEA mean monthly demand by year:", mea.groupby(mea.index.year).mean().round(0).to_dict())
print("MEA mean monthly demand by quarter, 2022 to 2023:",
      {str(k): v for k, v in mea["2022-01-01":"2023-12-01"].groupby(mea["2022-01-01":"2023-12-01"].index.to_period("Q")).mean().round(0).items()})
print("MEA series starting 2022-01:", int((cm[cm["Region"] == "Middle East & Africa"].groupby("SKU_ID")["Date"].min() == "2022-01-01").sum()))

scope = ev_month[ev_month["Event_ID"].isin(["EV-038", "EV-039", "EV-052"])].groupby("Event_ID").first()
print(scope[["Scope_Type", "Scope_Value", "Scope_Customer", "Scope_Region"]].to_string())
rows = []
hel, ind = cm["Customer_Name"] == scope.loc["EV-052", "Scope_Customer"], cm["Region"] == scope.loc["EV-052", "Scope_Region"]
for name, m in [("Helios India (scope)", hel & ind), ("Helios other regions", hel & ~ind), ("Other customers India", ~hel & ind)]:
    b, a = lvl(m, "2024-09-01", "2025-08-01"), lvl(m, "2025-09-01", "2026-10-01")
    rows.append({"event": "EV-052", "group": name, "before": b, "during_or_after": a, "change_pct": (a / b - 1) * 100})
nex, eu = cm["Customer_Name"] == scope.loc["EV-038", "Scope_Customer"], cm["Region"] == scope.loc["EV-038", "Scope_Region"]
for name, m in [("Nexon Europe (scope)", nex & eu), ("Other customers Europe", ~nex & eu)]:
    b = (lvl(m, "2023-07-01", "2023-09-01") + lvl(m, "2023-12-01", "2024-02-01")) / 2
    a = lvl(m, "2023-10-01", "2023-11-01")
    rows.append({"event": "EV-038", "group": name, "before": b, "during_or_after": a, "change_pct": (a / b - 1) * 100})
ex = cm["Sales_Channel"] == scope.loc["EV-039", "Scope_Value"]
for name, m in [("Export (scope)", ex), ("Export Europe and MEA", ex & cm["Region"].isin(["Europe", "Middle East & Africa"])),
                ("Other channels", ~ex)]:
    b = (lvl(m, "2023-10-01", "2023-12-01") + lvl(m, "2024-04-01", "2024-06-01")) / 2
    a = lvl(m, "2024-01-01", "2024-03-01")
    rows.append({"event": "EV-039", "group": name, "before": b, "during_or_after": a, "change_pct": (a / b - 1) * 100})
brk = pd.DataFrame(rows)
display(brk.round(1))
''')
concl("concl_handover")

# ---------------------------------------------------------------------------
code("series_profile", """
Write one row per series for 04_features: intermittency fields, family, powertrain, size class, latest customer and channel, launch and EOL dates, last-12-month demand and flag counts. The 10 cold-start test series are added with `SB_Class = no_history` and their attributes from `test.csv` and the master, so every test series has a profile.
""", r'''
flags = ["Was_Negative", "Likely_Zero_Order", "Is_ERP_Migration", "Possible_Constraint", "Is_Stockout", "Backorder_Adjusted",
         "Is_One_Off_Order", "Region_Recovered", "Is_Before_Launch"]
fc = cm.groupby(SERIES)[flags].sum().add_prefix("n_")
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
prof.to_parquet(DATA + "series_profile.parquet", index=False)
print("series_profile:", prof.shape, "| SB_Class:", prof["SB_Class"].value_counts().to_dict())
print("\nFiles in reports/eda/:")
for f in sorted(os.listdir(OUT)):
    print(f"  {f}: {len(pd.read_csv(OUT + f)):,} rows")
''', heading="## 11. Export")

code("asserts", """
Checks on the exported tables. If any fails, the notebook stops.
""", r'''
it = pd.read_csv(OUT + "intermittency_by_series.csv")
assert not it.duplicated(SERIES).any(), "duplicate series in intermittency table"
assert len(it) == len(hist_series), "intermittency table does not cover every history series"
assert set(it["SB_Class"]) <= {"smooth", "erratic", "intermittent", "lumpy"}, "unknown SB class"
sp = pd.read_parquet(DATA + "series_profile.parquet")
chk = test_series.merge(sp[SERIES + ["SB_Class"]], on=SERIES, how="left")
assert chk["SB_Class"].notna().all(), "test series missing from series_profile"
assert (chk["SB_Class"] == "no_history").sum() == 10
mlc = pd.read_csv(OUT + "macro_lag_correlations.csv")
assert len(mlc) == 7 * 8 * 7 and not mlc.duplicated(["Product_Family", "Indicator", "Lag"]).any()
assert mlc[["Corr_Full", "Corr_ExCOVID", "Corr_2021H2_2022", "Corr_2023_2026"]].notna().all().all()
assert len(pd.read_csv(OUT + "macro_best_lag.csv")) == 56
KEYS = {"seasonal_index_region.csv": ["Region", "Month", "Index"],
        "seasonal_index_family_region.csv": ["Product_Family", "Region", "Month", "Index"],
        "intermittency_by_series.csv": ["SKU_ID", "Region", "SB_Class", "ADI", "CV2"],
        "powertrain_trend.csv": ["Year", "Product_Family", "Powertrain_Application", "Units"],
        "macro_lag_correlations.csv": ["Product_Family", "Indicator", "Lag"],
        "macro_best_lag.csv": ["Product_Family", "Indicator", "Best_Lag_Full", "Best_Lag_ExCOVID"],
        "launch_curves.csv": ["pair", "months_since_launch"]}
for f, cols in KEYS.items():
    t = pd.read_csv(OUT + f)
    assert t[cols].notna().all().all(), f"NaN in key columns of {f}"
assert sp[SERIES + ["SB_Class", "Product_Family"]].notna().all().all()
assert len(pd.read_csv(OUT + "seasonal_index_region.csv")) == 6 * 12
print("All checks passed.")
''')

md(RESULTS.get("summary", "## 12. Summary\n\nPending."))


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
