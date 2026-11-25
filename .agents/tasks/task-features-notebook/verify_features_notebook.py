"""Structural and output checks for notebooks/04_features.ipynb (run from workspace root).

Default: checks the executed notebook and the real outputs in data/processed/ and reports/features/.
Options:
  VERIFY_FEAT_DIR=/tmp/r5_base   read the 04 outputs (features_train/test/pc_uplift.parquet, cold_start_base.csv,
                                 feature_dictionary.csv, origin_summary.csv) from this folder, for example the
                                 DEV_OUT folder of dev_run.py. Inputs (clean_monthly, events_monthly) stay at data/processed/.
  --outputs-only                 skip the notebook-structure block (it needs an executed notebook) and the
                                 summary-text check; run the output checks, recomputations and the leakage test.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

NB = "notebooks/04_features.ipynb"
DATA = "data/processed/"
OUT = "reports/features/"
FEAT_DIR = os.environ.get("VERIFY_FEAT_DIR")
FEAT_OUT = FEAT_DIR.rstrip("/") + "/" if FEAT_DIR else None
F_DATA = FEAT_OUT or DATA  # 04 output tables
F_OUT = FEAT_OUT or OUT    # 04 output reports
OUTPUTS_ONLY = "--outputs-only" in sys.argv[1:]
assert set(sys.argv[1:]) <= {"--outputs-only"}, f"unknown arguments {sys.argv[1:]}"
if FEAT_OUT:
    print(f"verify: 04 outputs read from {FEAT_OUT}")
nb = json.load(open(NB))
cells = nb["cells"]
src = lambda c: "".join(c["source"])
n_code = n_png = n_dec = 0
last = None

# --- notebook structure -----------------------------------------------------
if OUTPUTS_ONLY:
    print("verify: --outputs-only, notebook-structure checks skipped")
else:
    assert nb["metadata"]["kernelspec"]["name"] == "python3"
    n_code = n_png = 0
    for i, c in enumerate(cells):
        if c["cell_type"] == "code":
            n_code += 1
            assert i > 0 and cells[i - 1]["cell_type"] == "markdown", f"cell {i} not preceded by markdown"
            prev = src(cells[i - 1])
            assert "**Purpose:**" in prev and "**Result:**" in prev, f"cell {i} markdown lacks Purpose/Result"
            assert "Pending" not in prev, f"cell {i} result pending"
            assert src(c).strip(), f"cell {i} empty"
            assert c.get("execution_count") is not None, f"cell {i} not executed"
            for o in c.get("outputs", []):
                assert o["output_type"] != "error", f"cell {i} has error output"
                if o["output_type"] == "stream" and o["name"] == "stderr":
                    print(f"warning: cell {i} stderr: {''.join(o['text'])[:200]}")
                if "image/png" in o.get("data", {}):
                    n_png += 1
        else:
            s = src(c)
            assert "\u2014" not in s and "\u2013" not in s, f"cell {i} has a dash character"
            assert "Pending" not in s, f"cell {i} pending"
    assert n_png >= 4, f"only {n_png} image outputs"
    md_text = [src(c) for c in cells if c["cell_type"] == "markdown"]
    assert md_text[0].startswith("# 04 Feature engineering") and all(k in md_text[0] for k in ["**Goal:**", "**Inputs:**", "**Outputs:**", "**How to read"])
    n_dec = sum("**Decision for 05:**" in t for t in md_text)
    assert n_dec >= 6, f"only {n_dec} decision cells"
    last = src(cells[-1])
    assert cells[-1]["cell_type"] == "markdown" and last.startswith("## 13. Summary"), "summary missing"
    assert "05_modeling" in last

# --- outputs -----------------------------------------------------------------
SERIES = ["SKU_ID", "Region"]
KEYS = ["Origin", "Date", "SKU_ID", "Region"]
for f in [F_DATA + "features_train.parquet", F_DATA + "features_test.parquet", F_DATA + "features_pc_uplift.parquet",
          F_DATA + "cold_start_base.csv", F_OUT + "feature_dictionary.csv", F_OUT + "origin_summary.csv"]:
    assert os.path.exists(f), f"missing {f}"

test = pd.read_csv("student_data/test.csv")
ft = pd.read_parquet(F_DATA + "features_test.parquet")
assert len(ft) == len(test) == 58219, len(ft)
assert (ft["Date"].dt.strftime("%Y-%m").to_numpy() == test["Date"].to_numpy()).all(), "test Date order"
assert (ft["SKU_ID"].astype(str).to_numpy() == test["SKU_ID"].to_numpy()).all(), "test SKU order"
assert (ft["Region"].astype(str).to_numpy() == test["Region"].to_numpy()).all(), "test Region order"
mdiff = lambda df: (df["Date"].dt.year - df["Origin"].dt.year) * 12 + df["Date"].dt.month - df["Origin"].dt.month
assert ft["h"].between(1, 19).all() and (mdiff(ft) == ft["h"]).all()
assert (ft["Origin"] == pd.Timestamp("2026-10-01")).all()
assert not {"y", "w_train"} & set(ft.columns), "targets in the test table"

tr = pd.read_parquet(F_DATA + "features_train.parquet")
assert not tr.duplicated(KEYS).any(), "duplicate training keys"
assert (tr["Date"] <= pd.Timestamp("2026-10-01")).all() and (tr["Date"] > tr["Origin"]).all()
assert (mdiff(tr) == tr["h"]).all() and tr["h"].between(1, 19).all()
assert tr["Origin"].nunique() == 22, tr["Origin"].nunique()
assert set(ft.columns) == set(tr.columns) - {"y", "y_pc_uplift", "w_train", "w_train_pc", "Is_PC_target"}
fd = pd.read_csv(F_OUT + "feature_dictionary.csv")
assert set(fd["column"]) == set(tr.columns) and not fd["column"].duplicated().any(), "dictionary coverage"
assert fd[["column", "group", "dtype", "description", "computed_from", "leakage_safe"]].notna().all().all()
num = tr.select_dtypes("number").columns
assert all(str(tr[c].dtype) in ("float32", "int8") for c in num), "numeric columns must be float32 or int8"
pc = pd.read_parquet(F_DATA + "features_pc_uplift.parquet")
GT_COLS = ["fr_level_12", "fr_trend_12_24", "fam_trend_12_24", "reg_trend_12_24", "fr_share_12", "fr_share_change"]
for name, tab in [("train", tr), ("test", ft), ("pc_uplift", pc)]:
    for c in GT_COLS:
        if name == "pc_uplift" and c == "reg_trend_12_24":
            assert c not in tab.columns, "reg_trend_12_24 must stay out of features_pc_uplift"
            continue
        assert c in tab.columns and str(tab[c].dtype) == "float32", f"{name}: group trend column {c} missing or not float32"
assert sorted(fd.loc[fd["group"] == "group_trend", "column"]) == sorted(GT_COLS), "dictionary group_trend"
assert not pc.duplicated(KEYS).any() and set(pc["SKU_ID"].astype(str).str[:3]) == {"ELA"}
ela_tr = tr.loc[tr["Product_Family"] == "Electrical Assemblies", KEYS]
ela_ft = ft.loc[ft["Product_Family"] == "Electrical Assemblies", KEYS]
pc_keys = pc[KEYS].astype(str)
exp_keys = pd.concat([ela_tr, ela_ft], ignore_index=True).astype(str)
assert len(pc) == len(exp_keys) and pc["Origin"].nunique() == 23, "uplift table must cover every ELA training and test row"
assert (pc_keys.to_numpy() == exp_keys.to_numpy()).all(), "uplift keys must follow features_train then features_test order"
assert list(tr["SB_Class_24"].cat.categories) == ["smooth", "erratic", "intermittent", "lumpy", "too_few_orders", "no_history"]
cb = pd.read_csv(F_DATA + "cold_start_base.csv")
assert np.allclose(cb["base_plain"], [315.1, 314.6, 364.0], atol=0.1) and np.allclose(cb["base_taper"], [271.7, 284.7, 288.2], atol=0.1)
osum = pd.read_csv(F_OUT + "origin_summary.csv")
assert len(osum) == 23 and osum.loc[osum["role"] != "test", "rows"].sum() == len(tr)

# --- independent recomputation from clean_monthly ---------------------------
cm = pd.read_parquet(DATA + "clean_monthly.parquet").sort_values(SERIES + ["Date"])
cm["y"] = cm["Units_Demand"].where(~cm["Likely_Zero_Order"], 0.0)
cm["yh"] = cm["y"].where(~(cm["Is_COVID"] | cm["Is_One_Off_Order"] | cm["Possible_Constraint"]))
cm["prev_c"] = cm.groupby(SERIES)["Customer_Name"].shift(1)
switch = cm[cm["prev_c"].notna() & (cm["prev_c"] != cm["Customer_Name"])].groupby(SERIES)["Date"].max()
rng = np.random.default_rng(2024)
n_checked = 0
for od in [pd.Timestamp("2023-09-01"), pd.Timestamp("2025-09-01")]:
    sub = tr[(tr["Origin"] == od) & (tr["h"] == 1)].set_index(SERIES)
    pick = sub.index[rng.choice(len(sub), 60, replace=False)]
    pick = pick.append(pd.MultiIndex.from_tuples([k for k in switch.index if k in sub.index and k not in pick], names=pick.names))
    hist = cm[cm["Date"] <= od].set_index(SERIES)
    for key in pick:
        s = hist.loc[[key]]
        lev = s[s["Date"] >= switch[key]] if key in switch.index and switch[key] <= od else s
        rm12 = lev.loc[lev["Date"] > od - pd.DateOffset(months=12), "yh"].mean()
        nk12 = float(lev.loc[lev["Date"] > od - pd.DateOffset(months=12), "yh"].notna().sum())
        pos = s.loc[s["yh"] > 0, "Date"]
        msl = (od.year - pos.max().year) * 12 + od.month - pos.max().month if len(pos) else np.nan
        row = sub.loc[key]
        for exp, got in [(rm12, row["roll_mean_12"]), (msl, row["months_since_last_order"]), (nk12, row["n_known_12"])]:
            assert (np.isnan(exp) and np.isnan(got)) or abs(exp - got) <= 1e-3 * max(1.0, abs(exp)), (od, key, exp, got)
            n_checked += 1

# --- summary counts: all history series vs the test table ---------------------
ft_s = ft.drop_duplicates(SERIES)
ft_cls = ft_s["SB_Class_24"].value_counts()
assert len(ft_s) == 3068 and int(ft_cls["too_few_orders"]) == 0 and int(ft_cls["no_history"]) == 10
assert int(ft_s["dormant"].sum()) == 16, int(ft_s["dormant"].sum())
for k, v in {"smooth": 2213, "intermittent": 763, "erratic": 68, "lumpy": 14}.items():
    assert int(ft_cls[k]) == v, (k, int(ft_cls[k]))
assert OUTPUTS_ONLY or "too_few_orders 0, no_history 10, 16 dormant" in last, "summary must give the test-table intermittency counts"

# --- (a) per-origin seasonal index, recomputed with pandas from clean_monthly --
W13 = np.r_[0.5, np.ones(11), 0.5] / 12
mi_of = lambda d: (d.year - 2019) * 12 + d.month - 1
EXCL = set(range(mi_of(pd.Timestamp("2019-09-01")), mi_of(pd.Timestamp("2021-02-01")) + 1)) | \
    {mi_of(pd.Timestamp(d)) for d in ["2022-11-01", "2022-12-01", "2023-01-01"]}
ALL_M = pd.date_range("2019-01-01", "2026-10-01", freq="MS")
grp = cm.assign(known=cm["y"].notna(), yk=cm["y"].fillna(0.0))


def scaled_totals(by, frame=grp):
    g = frame.groupby(by + ["Date"]).agg(tot=("yk", "sum"), cells=("yk", "size"), known=("known", "sum"))
    ys = (g["tot"] * g["cells"] / g["known"]).where(g["known"] > 0)
    return ys.unstack("Date").reindex(columns=ALL_M)


def month_index_at(ys_row, o):
    v = ys_row[:o + 1]
    ratios = {c: [] for c in range(12)}
    for m in range(6, o - 5):
        if m in EXCL:
            continue
        ma = float(np.dot(v[m - 6:m + 7], W13))
        if np.isfinite(ma) and ma > 0 and np.isfinite(v[m]):
            ratios[m % 12].append(v[m] / ma)
    return np.array([np.mean(ratios[c]) if ratios[c] else np.nan for c in range(12)]), \
        np.array([len(ratios[c]) for c in range(12)])


ys_reg, ys_fr = scaled_totals(["Region"]), scaled_totals(["Product_Family", "Region"])
n_si = 0
for od, tab in [(pd.Timestamp("2021-06-01"), tr), (pd.Timestamp("2023-03-01"), tr), (pd.Timestamp("2025-03-01"), tr),
                (pd.Timestamp("2026-09-01"), tr), (pd.Timestamp("2026-10-01"), ft)]:
    o = mi_of(od)
    sir = {}
    for reg, row in ys_reg.iterrows():
        idx, _ = month_index_at(row.to_numpy(float), o)
        idx = np.where(np.isfinite(idx), idx, 1.0)
        sir[reg] = idx / idx.mean()
    sif = {}
    for (fam, reg), row in ys_fr.iterrows():
        idx, n = month_index_at(row.to_numpy(float), o)
        idx = (n * np.nan_to_num(idx) + 2 * sir[reg]) / (n + 2)
        sif[(fam, reg)] = idx / idx.mean()
    rows_o = tab[tab["Origin"] == od].drop_duplicates(["Product_Family", "Region", "month"])
    for r in rows_o[["Product_Family", "Region", "month", "si_region_t", "si_famreg_t"]].itertuples(index=False):
        exp_r, exp_f = sir[r.Region][r.month - 1], sif[(r.Product_Family, r.Region)][r.month - 1]
        assert abs(exp_r - r.si_region_t) <= 1e-4, ("si_region_t", od, r.Region, r.month, exp_r, r.si_region_t)
        assert abs(exp_f - r.si_famreg_t) <= 1e-4, ("si_famreg_t", od, r.Product_Family, r.Region, r.month, exp_f, r.si_famreg_t)
        n_si += 2
    # the index is frozen at the origin: one value per (origin, group, calendar month)
    assert not tab[tab["Origin"] == od].groupby(["Product_Family", "Region", "month"], observed=True)["si_famreg_t"].nunique().gt(1).any()

# --- (a2) group trend features, recomputed with pandas from clean_monthly on y_hist ---
grp_h = cm.assign(known=cm["yh"].notna(), yk=cm["yh"].fillna(0.0))
ysh_fr, ysh_fam = scaled_totals(["Product_Family", "Region"], grp_h), scaled_totals(["Product_Family"], grp_h)
ysh_reg = scaled_totals(["Region"], grp_h)


def rel_close(exp, got):
    exp, got = np.asarray(exp, float), np.asarray(got, float)
    return (np.isnan(exp) & np.isnan(got)) | (np.abs(exp - got) <= 1e-4 * np.maximum(np.abs(exp), 1e-9))


n_gt, n_young = 0, 0
# 2022-06: Middle East & Africa entered in 2022, so its months o-23..o-12 are all unknown and its trends must be NaN
for od, tab in [(pd.Timestamp("2022-06-01"), tr), (pd.Timestamp("2023-03-01"), tr), (pd.Timestamp("2025-03-01"), tr),
                (pd.Timestamp("2026-10-01"), ft)]:
    w12 = ALL_M[(ALL_M > od - pd.DateOffset(months=12)) & (ALL_M <= od)]
    w24 = ALL_M[(ALL_M > od - pd.DateOffset(months=24)) & (ALL_M <= od)]
    w_old = w24[:12]
    assert len(w12) == 12 and len(w24) == 24 and w_old.max() < w12.min()

    def trend(ys):
        m12, m24 = ys[w12].mean(axis=1), ys[w24].mean(axis=1)
        return (m12 / m24).where((m24 > 0) & ys[w_old].notna().any(axis=1))

    fr_tr, fam_tr, reg_tr = trend(ysh_fr), trend(ysh_fam), trend(ysh_reg)
    fr_lev = ysh_fr[w12].mean(axis=1)
    hh = cm[cm["Date"] <= od]
    st = hh.groupby(SERIES).agg(n_known=("yh", "count"), fam=("Product_Family", "first"))
    fr_of = [st["fam"], st.index.get_level_values("Region")]
    st["s12"] = hh[hh["Date"].isin(w12)].groupby(SERIES)["yh"].sum().reindex(st.index).fillna(0.0)
    st["g12"] = st.groupby(fr_of)["s12"].transform("sum")
    st["share"] = (st["s12"] / st["g12"]).where((st["n_known"] > 0) & (st["g12"] > 0))
    st["s_old"] = hh[hh["Date"].isin(w_old)].groupby(SERIES)["yh"].sum(min_count=1).reindex(st.index)
    st["g_old"] = st["s_old"].fillna(0.0).groupby(fr_of).transform("sum")
    st["share_old"] = (st["s_old"] / st["g_old"]).where(st["s_old"].notna() & (st["g_old"] > 0))
    st["share_change"] = (st["share"] / st["share_old"]).where(st["share_old"] > 0)
    rows = tab[tab["Origin"] == od]
    rows = (rows[rows["h"] == 1] if "y" in rows.columns else rows).drop_duplicates(SERIES)
    k = rows[SERIES + ["Product_Family"] + GT_COLS].astype({"SKU_ID": str, "Region": str, "Product_Family": str})
    assert k["Product_Family"].nunique() == 7 and k["Region"].nunique() == 6, "all groups must be covered"
    fr_key = pd.MultiIndex.from_arrays([k["Product_Family"], k["Region"]])
    s_key = pd.MultiIndex.from_arrays([k["SKU_ID"], k["Region"]])
    checks = {"fr_level_12": fr_lev.reindex(fr_key).to_numpy(), "fr_trend_12_24": fr_tr.reindex(fr_key).to_numpy(),
              "fam_trend_12_24": fam_tr.reindex(k["Product_Family"]).to_numpy(),
              "reg_trend_12_24": reg_tr.reindex(k["Region"]).to_numpy(),
              "fr_share_12": st["share"].reindex(s_key).to_numpy(), "fr_share_change": st["share_change"].reindex(s_key).to_numpy()}
    for col, exp in checks.items():
        ok = rel_close(exp, k[col].to_numpy())
        assert ok.all(), (col, od, k.loc[~ok, SERIES + [col]].head(), exp[~ok][:5])
        assert np.isfinite(exp).sum() > 0.8 * len(exp) or col in ("fr_share_12", "fr_share_change"), (col, od)
        n_gt += len(exp)
    young = (k["Region"] == "Middle East & Africa").to_numpy()
    if od.year == 2022:
        assert young.sum() > 0 and k.loc[young, ["fr_trend_12_24", "reg_trend_12_24"]].isna().all().all(), \
            "young group must have NaN trends, not a flat 1.0"
        n_young += int(young.sum())
    assert not (k[["fr_trend_12_24", "fam_trend_12_24", "reg_trend_12_24"]] == 1.0).any().any(), (od, "exact 1.0 trend")
# the guard holds at every training origin: no trend reads exactly 1.0
assert not (tr[["fr_trend_12_24", "fam_trend_12_24", "reg_trend_12_24"]] == 1.0).any().any(), "exact 1.0 trend in features_train"

# --- (b) customer-event scoping -----------------------------------------------
evm = pd.read_parquet(DATA + "events_monthly.parquet")
cust_at = cm[["Date", "SKU_ID", "Region", "Customer_Name"]].rename(columns={"Date": "Origin", "Customer_Name": "cust_o"})
first_c = cm.groupby(SERIES)["Customer_Name"].first().rename("cust_first").reset_index()
test_c = test.groupby(SERIES)["Customer_Name"].first().rename("cust_test").reset_index()
n_ev = {}
for name, tab in [("train", tr), ("test", ft)]:
    k = tab[["Origin", "SKU_ID", "Region", "Customer_Name"]].astype({"SKU_ID": str, "Region": str, "Customer_Name": str})
    k = k.merge(cust_at, on=["Origin", "SKU_ID", "Region"], how="left").merge(first_c, on=SERIES, how="left") \
        .merge(test_c, on=SERIES, how="left")
    exp_c = k["cust_o"].fillna(k["cust_first"]).fillna(k["cust_test"])
    assert exp_c.notna().all() and (exp_c.to_numpy() == k["Customer_Name"].to_numpy()).all(), f"{name}: customer is not the one at the origin"
    for col, eid in [("orion_na_shutdown", "EV-062"), ("helios_india_line2", "EV-052"), ("nexon_strike", "EV-038")]:
        e = evm[evm["Event_ID"] == eid]
        exp = tab["Date"].isin(e["Date"]) & (k["Customer_Name"].to_numpy() == e["Scope_Customer"].iloc[0]) & \
            (k["Region"].to_numpy() == e["Scope_Region"].iloc[0])
        assert (tab[col].to_numpy() == exp.to_numpy().astype(int)).all(), f"{name}: {col} scope"
        n_ev[(name, col)] = int(exp.sum())
    e = evm[evm["Event_ID"] == "EV-039"]
    exp = tab["Date"].isin(e["Date"]) & (tab["Sales_Channel"].astype(str) == "Export") & \
        tab["Region"].astype(str).isin(["Europe", "Middle East & Africa"])
    assert (tab["red_sea_export"].to_numpy() == exp.to_numpy().astype(int)).all(), f"{name}: red_sea_export scope"
    n_ev[(name, "red_sea_export")] = int(exp.sum())
assert n_ev[("train", "orion_na_shutdown")] == 0 and n_ev[("test", "orion_na_shutdown")] == 124
assert n_ev[("train", "nexon_strike")] == 597 and n_ev[("train", "helios_india_line2")] > 0 and n_ev[("test", "helios_india_line2")] > 0

# --- (c) leakage test of the x1.28 uplift path ----------------------------------
# Exec the notebook's definition cells (no file writes), rebuild the uplift rows at three origins, check they
# equal features_pc_uplift.parquet, then replace every value after the origin with noise and rebuild.
import contextlib
import importlib.util
import io

import matplotlib
matplotlib.use("Agg")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("builder", os.path.join(HERE, "build_features_notebook.py"))
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)
DEF_CELLS = ["setup", "load", "targets", "design", "matrices", "customer_switch", "hist_features", "hist_pc_variant", "group_trend",
             "seasonal", "events", "macro", "lifecycle", "assemble"]
srcs = {p[0]: p[2] for kind, p in builder.CELLS if kind == "code"}
cwd = os.getcwd()
os.chdir(os.path.join(builder.ROOT, "notebooks"))
ns = {"display": lambda x: None}
try:
    with contextlib.redirect_stdout(io.StringIO()):
        for cid in DEF_CELLS:
            s = srcs[cid]
            if cid == "assemble":  # definitions only, not the full table build
                assert "\nt0 = time.time()" in s
                s = s.split("\nt0 = time.time()")[0]
            exec(compile(s, cid, "exec"), ns)
finally:
    os.chdir(cwd)
PC_COLS = [c for c in pc.columns if c not in KEYS + ["h"]]
assert set(GT_COLS) - {"reg_trend_12_24"} <= set(PC_COLS), "group trend columns must be in the uplift leakage test"
assert "reg_trend_12_24" not in PC_COLS, "reg_trend_12_24 must stay out of the uplift swap (region totals hold other families)"
cmp_eq = lambda a, b: a.equals(b) if a.dtype.name == "category" else np.array_equal(a.to_numpy(float), b.to_numpy(float), equal_nan=True)
n_leak = 0
for od in ["2021-06-01", "2022-06-01", "2023-03-01"]:
    o = mi_of(pd.Timestamp(od))
    ri, ti = ns["grid_rows"](o)
    keep = ns["ela"][ri]
    base = ns["build_rows"](o, ri[keep], ti[keep], ns["Yh_pc"], ns["Yt"])
    saved = pc[pc["Origin"] == pd.Timestamp(od)].reset_index(drop=True)
    assert len(base) == len(saved) and (base[KEYS + ["h"]].astype(str).to_numpy() == saved[KEYS + ["h"]].astype(str).to_numpy()).all()
    bad = [c for c in PC_COLS if not cmp_eq(base[c], saved[c])]
    assert not bad, f"rebuild differs from features_pc_uplift at {od}: {bad}"
    rng_n = np.random.default_rng(o)
    Yh_pc_n, Yt_n = ns["Yh_pc"].copy(), ns["Yt"].copy()
    Yh_pc_n[:, o + 1:] = rng_n.uniform(0, 5000, size=Yh_pc_n[:, o + 1:].shape)
    Yt_n[:, o + 1:] = rng_n.uniform(0, 5000, size=Yt_n[:, o + 1:].shape)
    noisy = ns["build_rows"](o, ri[keep], ti[keep], Yh_pc_n, Yt_n)
    leaked = [c for c in PC_COLS if not cmp_eq(base[c], noisy[c])]
    assert not leaked, f"uplift leakage at {od}: {leaked}"
    assert not cmp_eq(base["y"], noisy["y"]), "noise did not reach the targets, test is not meaningful"
    n_leak += len(base)

print("OK:", ("outputs only," if OUTPUTS_ONLY else f"{len(cells)} cells, {n_code} code cells, {n_png} charts, {n_dec} decision cells,"),
      f"outputs from {FEAT_OUT or DATA + ' and ' + OUT} |",
      f"train {len(tr):,} rows x {tr.shape[1]} cols, 22 origins | test {len(ft):,} rows aligned with test.csv |",
      f"pc_uplift {len(pc):,} rows | dictionary {len(fd)} columns | {n_checked} values recomputed from clean_monthly |",
      f"{n_si} seasonal index values recomputed at 5 origins | {n_gt} group trend values recomputed at 4 origins "
      f"({n_young} young-group rows NaN at 2022-06) |",
      "event scoping checked on train and test",
      f"(orion train/test {n_ev[('train', 'orion_na_shutdown')]}/{n_ev[('test', 'orion_na_shutdown')]}) |",
      f"uplift leakage test on {n_leak:,} ELA rows at 3 origins, {len(PC_COLS)} columns unchanged")
