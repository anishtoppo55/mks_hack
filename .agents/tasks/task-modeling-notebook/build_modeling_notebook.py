"""Build notebooks/05_modeling.ipynb from cell definitions.

Same pattern as the 04_features builder: each code cell is preceded by a markdown cell with
**Purpose:** and **Result:**. Result text and the Decision cells live in results.py
(RESULTS dict keyed by cell id) so they can be filled in after a first execution.
FEAT-003 appends the final fit, special cases, quantiles and submission after the
"save_backtest" cell (see the marker near the end of this file).

Run from workspace root:
venv/bin/python .agents/tasks/task-modeling-notebook/build_modeling_notebook.py
"""
import importlib.util
import os

import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
NB_PATH = os.path.join(ROOT, "notebooks", "05_modeling.ipynb")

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
    md(RESULTS.get(key, "**Decision:** Pending."))


# ---------------------------------------------------------------------------
md(RESULTS.get("title", "# 05 Modeling\n\nPending."))

# ---------------------------------------------------------------------------
code("setup", """
Load the libraries and set the folders (paths are relative to `notebooks/`). The four backtest origins come from the 04_features handover: 2023-03, 2023-09 and 2024-03 are the **backtest folds** used to take every decision, and 2025-03 is the **holdout fold** (targets 2025-04 to 2026-10) that is only used to confirm the decisions. LightGBM always runs with 8 threads and a fixed seed, so a re-run gives the same numbers.
""", r'''
import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import lightgbm as lgb

warnings.filterwarnings("ignore", message="Mean of empty slice")
np.seterr(divide="ignore", invalid="ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 200)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 110)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")

DATA = "../data/processed/"
RAW = "../student_data/"
FEAT = "../reports/features/"
OUT = "../reports/modeling/"
OUTPUTS = "../outputs/"
os.makedirs(OUT, exist_ok=True)
os.makedirs(OUTPUTS, exist_ok=True)

FOLDS = [pd.Timestamp(d) for d in ["2023-03-01", "2023-09-01", "2024-03-01", "2025-03-01"]]
BACKTEST, HOLDOUT = FOLDS[:3], FOLDS[3]
LAB = {B: B.strftime("%Y-%m") for B in FOLDS}
BT_LABELS, HO_LABEL = [LAB[B] for B in BACKTEST], LAB[HOLDOUT]
TEST_ORIGIN = pd.Timestamp("2026-10-01")
SERIES = ["SKU_ID", "Region"]
KEYS = ["Origin", "Date", "SKU_ID", "Region", "h"]
SEED, NUM_THREADS = 0, 8
T_START = time.time()
print("lightgbm", lgb.__version__, "| numpy", np.__version__, "| pandas", pd.__version__)
print("Backtest folds:", BT_LABELS, "| holdout fold:", HO_LABEL)
''', heading="## 1. Setup and load")

code("load", """
Load the 04_features tables and the feature dictionary. The tables are already stored as float32, int8 and category, so the full training table fits in about 300 MB. The model features are all columns that are not keys or targets, plus the horizon `h` and `Region` (both keys, but known for every row). `year` is dropped by default (04 decision, tested in experiment (c)); `SKU_ID` is not a feature, so the model has to learn from the series' history and attributes rather than memorise an ID.
""", r'''
tr = pd.read_parquet(DATA + "features_train.parquet")
te = pd.read_parquet(DATA + "features_test.parquet")
fdict = pd.read_csv(FEAT + "feature_dictionary.csv")
GROUPS = fdict.groupby("group")["column"].apply(list).to_dict()
FEATURES_ALL = [c for c, g in zip(fdict["column"], fdict["group"]) if g not in ("key", "target")] + ["h", "Region"]
FEATURES = [c for c in FEATURES_ALL if c != "year"]
CATEG = [c for c in FEATURES_ALL if str(tr[c].dtype) == "category"]
assert len(tr) == 1_040_076 and len(te) == 58_219 and tr["Origin"].nunique() == 22
assert not [c for c in tr.columns if tr[c].dtype == np.float64], "float64 column found"
print(f"features_train: {len(tr):,} rows x {tr.shape[1]} columns, {tr.memory_usage(deep=True).sum() / 1e6:.0f} MB, "
      f"{tr['Origin'].nunique()} origins {tr['Origin'].min():%Y-%m} to {tr['Origin'].max():%Y-%m}")
print(f"features_test: {len(te):,} rows x {te.shape[1]} columns, origin {te['Origin'].unique()[0]:%Y-%m}")
print("Columns per group:", {g: len(c) for g, c in GROUPS.items()})
print(f"Model features: {len(FEATURES)} ({len(CATEG)} categorical: {', '.join(CATEG)})")
print("dtypes:", tr.dtypes.astype(str).value_counts().to_dict())
''')

# ---------------------------------------------------------------------------
code("harness", """
The backtest harness. `wape(a, f) = sum|a - f| / sum(a)` and `bias(a, f) = (sum f - sum a) / sum a` (positive bias = over-forecast). `metrics(df, f, by)` returns WAPE, bias, actual sum, forecast sum and rows, overall or by a column (`Product_Family`, `Region`, `h`, `h_bucket` with buckets 1-3, 4-6, 7-12, 13-19, `SB_Class_24`). For a fold with origin B the model is trained on rows with `Date <= B` (every origin whose target month is already known at B) and scored on the rows with `Origin == B`, `w_train == 1` and known `y`, which are the 19 months after B. The main number is the **pooled WAPE**: all scored rows of the folds put together, so a large fold counts more. `pooled_backtest` pools the three backtest folds and `pooled_all` adds the holdout. The scored rows are kept in one frame `bt`, and every model adds one forecast column `f_<model>` to it.
""", r'''
def wape(a, f):
    a, f = np.asarray(a, float), np.asarray(f, float)
    return np.abs(a - f).sum() / a.sum()


def bias(a, f):
    a, f = np.asarray(a, float), np.asarray(f, float)
    return (f.sum() - a.sum()) / a.sum()


def metrics(df, fcol, by=None, acol="y"):
    a, f = df[acol].astype(float), df[fcol].astype(float)
    keys = df[by] if by else pd.Series("all", index=df.index)
    g = pd.DataFrame({"actual": a, "forecast": f, "abs_err": (a - f).abs()}).groupby(keys, observed=True)
    out = g.sum()
    out["rows"] = g.size()
    out["WAPE"] = out["abs_err"] / out["actual"]
    out["bias"] = (out["forecast"] - out["actual"]) / out["actual"]
    return out[["WAPE", "bias", "actual", "forecast", "rows"]]


def fold_table(df, cols, stat="WAPE"):
    """WAPE (or bias) per fold, pooled over the backtest folds and pooled over all folds, one row per model."""
    rows = {}
    for c in cols:
        d = df[df[c].notna()]
        r = {fl: (wape if stat == "WAPE" else bias)(g["y"], g[c]) for fl, g in d.groupby("fold")}
        b = d[d["fold"].isin(BT_LABELS)]
        r["pooled_backtest"] = (wape if stat == "WAPE" else bias)(b["y"], b[c])
        if d["fold"].nunique() == 4:
            r["pooled_all"] = (wape if stat == "WAPE" else bias)(d["y"], d[c])
        rows[c] = r
    return pd.DataFrame(rows).T


def train_mask(B, wcol="w_train", ycol="y"):
    return (tr["Date"] <= B) & (tr[wcol] == 1) & tr[ycol].notna()


LEVELS = ["Product_Family", "Region", "h", "h_bucket", "SB_Class_24"]
BT_COLS = KEYS + ["y", "Product_Family", "Powertrain_Application", "Customer_Name", "SB_Class_24", "dormant",
                  "si_famreg_t", "y_same_month", "roll_mean_12"]
bt = tr.loc[tr["Origin"].isin(FOLDS) & (tr["w_train"] == 1) & tr["y"].notna(), BT_COLS].copy()
bt["fold"] = bt["Origin"].dt.strftime("%Y-%m")
bt["h_bucket"] = pd.cut(bt["h"], [0, 3, 6, 12, 19], labels=["1-3", "4-6", "7-12", "13-19"])
SCORE_IDX = {B: bt.index[bt["Origin"] == B] for B in FOLDS}
rows = []
for B in FOLDS:
    m = train_mask(B)
    assert tr.loc[m, "Date"].max() <= B, f"training row after the fold origin {B:%Y-%m}"
    all_b = tr["Origin"] == B
    rows.append({"fold": LAB[B], "role": "holdout" if B == HOLDOUT else "backtest", "train_rows": int(m.sum()),
                 "train_origins": int(tr.loc[m, "Origin"].nunique()), "last_train_date": tr.loc[m, "Date"].max().strftime("%Y-%m"),
                 "score_rows": len(SCORE_IDX[B]), "excluded_rows": int(all_b.sum() - len(SCORE_IDX[B])),
                 "targets": f"{bt.loc[SCORE_IDX[B], 'Date'].min():%Y-%m} to {bt.loc[SCORE_IDX[B], 'Date'].max():%Y-%m}",
                 "actual_units": bt.loc[SCORE_IDX[B], "y"].sum()})
fold_sizes = pd.DataFrame(rows).set_index("fold")
display(fold_sizes)
print("Assert passed: no training row of any fold has Date > fold origin.")
print(f"Scored rows over the 4 folds: {len(bt):,} ({bt['y'].sum():,.0f} units); backtest folds {bt['fold'].isin(BT_LABELS).sum():,}")
''', heading="## 2. Backtest harness")

# ---------------------------------------------------------------------------
code("baselines", """
Two baselines from problem.md section 8.5, built only from features frozen at the origin. **Seasonal naive** (`f_snaive`): the same calendar month in the last year before the origin (`y_same_month`); if that month is unknown it falls back to the 12-month mean and then to 0. **Moving average** (`f_ma12`): the mean of the last 12 known months (`roll_mean_12`), 0 when there is none. These are the bars every model below has to beat.
""", r'''
bt["f_snaive"] = bt["y_same_month"].fillna(bt["roll_mean_12"]).fillna(0).astype(np.float32)
bt["f_ma12"] = bt["roll_mean_12"].fillna(0).astype(np.float32)
print("WAPE per fold:")
display(fold_table(bt, ["f_snaive", "f_ma12"]))
print("Bias per fold:")
display(fold_table(bt, ["f_snaive", "f_ma12"], "bias"))
print("Seasonal naive fallbacks: y_same_month missing on", f"{bt['y_same_month'].isna().sum():,}", "rows,",
      f"roll_mean_12 also missing on {(bt['y_same_month'].isna() & bt['roll_mean_12'].isna()).sum():,}")
base_by = pd.concat({m: metrics(bt, m, "h_bucket")["WAPE"] for m in ["f_snaive", "f_ma12"]}, axis=1)
print("Pooled WAPE (all 4 folds) by horizon bucket:")
display(base_by)
print("Pooled WAPE (all 4 folds) by family:")
display(pd.concat({m: metrics(bt, m, "Product_Family")["WAPE"] for m in ["f_snaive", "f_ma12"]}, axis=1))
''', heading="## 3. Baselines")
concl("concl_baselines")

# ---------------------------------------------------------------------------
code("intermittent", """
Croston, SBA and TSB for intermittent demand, written as short numpy loops that update all series at once, month by month, up to the origin. They run on the history matrix built from `clean_monthly` exactly as in 04: `y` = `Units_Demand` with `Likely_Zero_Order` set to 0, and the COVID months, the THM-044 one-off order and the `Possible_Constraint` cells hidden (unknown months are skipped, they do not count as zeros). **Croston** smooths the order size `z` and the interval between orders `p` with the same `alpha` and forecasts `z / p`; **SBA** multiplies Croston by `1 - alpha / 2` to remove its known upward bias; **TSB** smooths the order size and the order probability every month (both with `alpha`) and forecasts `probability x size`, so it decays when orders stop. Each gives a flat forecast for the 19 months; the seasonal variant multiplies it by `si_famreg_t`. `alpha` (0.1, 0.2, 0.3) and flat vs seasonal are chosen per method on the intermittent and lumpy rows of the backtest folds only.
""", r'''
cm = pd.read_parquet(DATA + "clean_monthly.parquet", columns=["Date", "SKU_ID", "Region", "Product_Family", "Units_Demand",
                                                               "Likely_Zero_Order", "Is_COVID", "Is_One_Off_Order",
                                                               "Possible_Constraint", "Was_Negative"])
cm["y"] = cm["Units_Demand"]
cm.loc[cm["Likely_Zero_Order"], "y"] = 0.0
cm["y_hist"] = cm["y"].where(~(cm["Is_COVID"] | cm["Is_One_Off_Order"] | cm["Possible_Constraint"]))
cm["mi"] = (cm["Date"].dt.year - 2019) * 12 + cm["Date"].dt.month - 1
sid_tab = cm[SERIES].drop_duplicates().sort_values(SERIES).reset_index(drop=True)
sid_tab["sid"] = np.arange(len(sid_tab))
cm = cm.merge(sid_tab, on=SERIES, how="left")
NS, NM = len(sid_tab), int(cm["mi"].max()) + 1
Yh = np.full((NS, NM), np.nan)
Yh[cm["sid"].to_numpy(), cm["mi"].to_numpy()] = cm["y_hist"].to_numpy()
mi_of = lambda ts: (ts.year - 2019) * 12 + ts.month - 1
bt["sid"] = bt[SERIES].astype(str).merge(sid_tab, on=SERIES, how="left")["sid"].to_numpy()
assert bt["sid"].notna().all()


def croston(Y, o, a):
    n = Y.shape[0]
    z, p, q = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n)
    for m in range(o + 1):
        x = Y[:, m]
        k = ~np.isnan(x)
        q = q + k
        d = k & (np.nan_to_num(x) > 0)
        first = d & np.isnan(z)
        z = np.where(first, x, np.where(d, z + a * (x - z), z))
        p = np.where(first, q, np.where(d, p + a * (q - p), p))
        q = np.where(d, 0, q)
    return np.where(np.isnan(z), 0.0, z / p)


def tsb(Y, o, a):
    n = Y.shape[0]
    z, pr = np.full(n, np.nan), np.full(n, np.nan)
    for m in range(o + 1):
        x = Y[:, m]
        k = ~np.isnan(x)
        d = (k & (np.nan_to_num(x) > 0)).astype(float)
        pr = np.where(k & np.isnan(pr), d, np.where(k, pr + a * (d - pr), pr))
        z = np.where((d > 0) & np.isnan(z), x, np.where(d > 0, z + a * (x - z), z))
    return np.nan_to_num(pr * z)


t0 = time.time()
ALPHAS = [0.1, 0.2, 0.3]
INT_CLASSES = ["intermittent", "lumpy"]
cand = {}
for a in ALPHAS:
    for B in FOLDS:
        o, idx = mi_of(B), SCORE_IDX[B]
        s = bt.loc[idx, "sid"].to_numpy().astype(int)
        cr, ts_ = croston(Yh, o, a)[s], tsb(Yh, o, a)[s]
        for meth, v in [("croston", cr), ("sba", cr * (1 - a / 2)), ("tsb", ts_)]:
            for seas in ["flat", "seasonal"]:
                col = f"{meth}|{a}|{seas}"
                cand.setdefault(col, pd.Series(np.nan, index=bt.index))
                cand[col].loc[idx] = v * (bt.loc[idx, "si_famreg_t"].to_numpy() if seas == "seasonal" else 1.0)
cand = pd.DataFrame(cand)
is_int = bt["SB_Class_24"].isin(INT_CLASSES)
sel = is_int & bt["fold"].isin(BT_LABELS)
grid = pd.DataFrame([{"method": c.split("|")[0], "alpha": float(c.split("|")[1]), "variant": c.split("|")[2],
                      "WAPE_backtest": wape(bt.loc[sel, "y"], cand.loc[sel, c]), "bias_backtest": bias(bt.loc[sel, "y"], cand.loc[sel, c]),
                      "WAPE_holdout": wape(bt.loc[is_int & (bt["fold"] == HO_LABEL), "y"], cand.loc[is_int & (bt["fold"] == HO_LABEL), c])}
                     for c in cand.columns])
display(grid.pivot_table(index=["method", "alpha"], columns="variant", values=["WAPE_backtest", "bias_backtest"]))
INT_CHOICE = {}
for meth, g in grid.groupby("method"):
    best = g.loc[g["WAPE_backtest"].idxmin()]
    INT_CHOICE[meth] = (float(best["alpha"]), best["variant"])
    bt[f"f_{meth}"] = cand[f"{meth}|{best['alpha']}|{best['variant']}"].astype(np.float32)
del cand
print("Chosen per method on the backtest folds:", INT_CHOICE, f"| computed in {time.time() - t0:.1f}s")
INT_MODELS = ["f_snaive", "f_ma12", "f_croston", "f_sba", "f_tsb"]
print("Intermittent and lumpy rows, WAPE per fold:")
display(fold_table(bt[is_int], INT_MODELS))
print("Intermittent and lumpy rows, bias per fold:")
display(fold_table(bt[is_int], INT_MODELS, "bias"))
print("Pooled WAPE over all 4 folds by class (erratic shown as a side table):")
display(pd.concat({m: metrics(bt[bt["SB_Class_24"].isin(INT_CLASSES + ["erratic"])], m, "SB_Class_24")["WAPE"]
                   for m in INT_MODELS}, axis=1))
d = bt[is_int]
p_ord = (d["y"] > 0).mean()
same = ((d["y"] > 0) == (d["y_same_month"] > 0))[d["y_same_month"].notna()].mean()
print(f"Why flat methods struggle here: {p_ord * 100:.1f}% of intermittent and lumpy target months have an order "
      f"(a flat forecast of the right level then gives WAPE near 2 x (1 - {p_ord:.2f}) = {2 * (1 - p_ord):.2f}); "
      f"order vs no-order matches the same month a year earlier on {same * 100:.1f}% of these rows | "
      f"mean actual {d['y'].mean():.1f}, mean TSB forecast {d['f_tsb'].mean():.1f}")
''', heading="## 4. Croston, SBA and TSB for intermittent series")
concl("concl_intermittent")

# ---------------------------------------------------------------------------
code("gbm_objectives", """
The main model: one global LightGBM on the direct design (one row per origin, series and target month, `h` as a feature). Training rows are the rows with `Date <= B`, `w_train == 1` and known `y`; all weights are then 1. Fixed hyperparameters: learning rate 0.1, 63 leaves, at least 200 rows per leaf, 80% of features per tree, 80% bagging, L2 penalty 1, 127 bins, seed 0, 8 threads, and LightGBM's `deterministic` mode with column-wise histograms (without it, two runs with 8 threads differed in the fourth decimal of WAPE). Three objectives are compared: **Tweedie** (variance power 1.3, a log-link model for zero-heavy counts), **Poisson**, and **L2 on log1p(y)** (back-transformed with `expm1`). Each objective is trained once with 300 rounds per backtest fold, and the forecasts after 100, 150, 200, 250 and 300 rounds are scored, so the number of rounds is chosen on the backtest folds without extra fits. The holdout is not used here. To keep the notebook short, this comparison runs on the three backtest folds only (9 fits).
""", r'''
BASE_PARAMS = dict(learning_rate=0.1, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
                   bagging_freq=1, lambda_l2=1.0, max_bin=127, seed=SEED, num_threads=NUM_THREADS, deterministic=True,
                   force_col_wise=True, verbose=-1)
OBJECTIVES = {"tweedie": {"objective": "tweedie", "tweedie_variance_power": 1.3},
              "poisson": {"objective": "poisson"},
              "l2_log1p": {"objective": "regression"}}
MAX_ROUNDS, CHECK = 300, [100, 150, 200, 250, 300]
pc = pd.read_parquet(DATA + "features_pc_uplift.parquet")
pc_tr = pc[pc["Origin"] < TEST_ORIGIN]
ELA_IDX = tr.index[tr["Product_Family"] == "Electrical Assemblies"]
assert len(ELA_IDX) == len(pc_tr) and (tr.loc[ELA_IDX, "h"].to_numpy() == pc_tr["h"].to_numpy()).all()
assert (tr.loc[ELA_IDX, "SKU_ID"].astype(str).to_numpy() == pc_tr["SKU_ID"].astype(str).to_numpy()).all()
assert (tr.loc[ELA_IDX, "Date"].to_numpy() == pc_tr["Date"].to_numpy()).all()
pc_tr = pc_tr.set_axis(ELA_IDX)
PC_COLS = [c for c in pc.columns if c not in KEYS]
FIT_LOG = []


def design(idx, feats, uplift=False):
    X = tr.loc[idx, feats]
    if uplift:
        X = X.copy()
        common = idx.intersection(ELA_IDX)
        for c in PC_COLS:
            if c in feats:
                X.loc[common, c] = pc_tr.loc[common, c]
    return X


def fit_predict(B, feats, obj, rounds, uplift=False, check=None):
    """Train on rows with Date <= B and predict the scored rows of fold B (after each round count in check)."""
    t = time.time()
    m = train_mask(B, "w_train_pc", "y_pc_uplift") if uplift else train_mask(B)
    idx = tr.index[m]
    assert tr.loc[idx, "Date"].max() <= B
    y = tr.loc[idx, "y_pc_uplift" if uplift else "y"].to_numpy(np.float64)
    ds = lgb.Dataset(design(idx, feats, uplift), np.log1p(y) if obj == "l2_log1p" else y,
                     categorical_feature=[c for c in feats if c in CATEG])
    booster = lgb.train({**BASE_PARAMS, **OBJECTIVES[obj]}, ds, rounds)
    del ds
    Xs = design(SCORE_IDX[B], feats, uplift)
    out = {}
    for k in (check or [rounds]):
        p = booster.predict(Xs, num_iteration=k)
        out[k] = np.clip(np.expm1(p) if obj == "l2_log1p" else p, 0, None).astype(np.float32)
    FIT_LOG.append({"fold": LAB[B], "objective": obj, "rounds": rounds, "uplift": uplift, "features": len(feats),
                    "train_rows": len(idx), "seconds": round(time.time() - t, 1)})
    return out, booster


t0 = time.time()
obj_pred = {}
for obj in OBJECTIVES:
    for B in BACKTEST:
        out, _ = fit_predict(B, FEATURES, obj, MAX_ROUNDS, check=CHECK)
        for k, p in out.items():
            obj_pred[(obj, k, B)] = p
bsel = bt["fold"].isin(BT_LABELS)
yb = np.concatenate([bt.loc[SCORE_IDX[B], "y"].to_numpy() for B in BACKTEST])
rows = []
for obj in OBJECTIVES:
    for k in CHECK:
        fb = np.concatenate([obj_pred[(obj, k, B)] for B in BACKTEST])
        r = {"objective": obj, "rounds": k, "WAPE_pooled_backtest": wape(yb, fb), "bias_pooled_backtest": bias(yb, fb)}
        r.update({LAB[B]: wape(bt.loc[SCORE_IDX[B], "y"], obj_pred[(obj, k, B)]) for B in BACKTEST})
        rows.append(r)
obj_tab = pd.DataFrame(rows)
display(obj_tab.set_index(["objective", "rounds"]))
best = obj_tab.loc[obj_tab["WAPE_pooled_backtest"].idxmin()]
OBJ, ROUNDS = best["objective"], int(best["rounds"])
for obj in OBJECTIVES:
    k_best = int(obj_tab.loc[obj_tab["objective"] == obj].sort_values("WAPE_pooled_backtest").iloc[0]["rounds"])
    bt[f"f_gbm_{obj}"] = np.float32(np.nan)
    for B in BACKTEST:
        bt.loc[SCORE_IDX[B], f"f_gbm_{obj}"] = obj_pred[(obj, k_best, B)]
print(f"Chosen: objective {OBJ}, {ROUNDS} rounds (pooled backtest WAPE {best['WAPE_pooled_backtest']:.4f}, "
      f"bias {best['bias_pooled_backtest']:+.4f}) | 9 fits in {time.time() - t0:.0f}s")
fig, ax = plt.subplots(figsize=(9, 4))
for obj, g in obj_tab.groupby("objective"):
    ax.plot(g["rounds"], g["WAPE_pooled_backtest"], marker="o", label=obj)
ax.set_xlabel("Boosting rounds")
ax.set_ylabel("Pooled WAPE, backtest folds")
ax.set_title("LightGBM objective and number of rounds (2023-03, 2023-09, 2024-03 folds)")
ax.legend()
plt.show()
''', heading="## 5. Global LightGBM")
concl("concl_objective")

code("gbm_holdout", """
Fit the chosen objective and round count on the holdout fold (train on `Date <= 2025-03`, score 2025-04 to 2026-10) and compare the global model with the baselines on every fold. `f_gbm` holds the chosen configuration on all four folds. The second table lists the 15 features with the largest total gain in the holdout model.
""", r'''
out, booster_ho = fit_predict(HOLDOUT, FEATURES, OBJ, ROUNDS)
bt["f_gbm"] = np.float32(np.nan)
for B in BACKTEST:
    bt.loc[SCORE_IDX[B], "f_gbm"] = obj_pred[(OBJ, ROUNDS, B)]
bt.loc[SCORE_IDX[HOLDOUT], "f_gbm"] = out[ROUNDS]
del obj_pred
print("WAPE per fold:")
display(fold_table(bt, ["f_snaive", "f_ma12", "f_gbm"]))
print("Bias per fold:")
display(fold_table(bt, ["f_snaive", "f_ma12", "f_gbm"], "bias"))
imp = pd.Series(booster_ho.feature_importance("gain"), index=booster_ho.feature_name()).sort_values(ascending=False)
display((imp / imp.sum()).head(15).rename("gain share").to_frame())
print(f"Holdout fit: {FIT_LOG[-1]['train_rows']:,} training rows in {FIT_LOG[-1]['seconds']}s | "
      f"features with zero gain: {int((imp == 0).sum())}")
''')

# ---------------------------------------------------------------------------
code("exp_setup", """
Experiments (a) to (e) change the GBM's training data or features, so each needs new fits. To bound the runtime they run on the three backtest folds only (3 fits per variant) with the chosen objective and rounds, and they are judged on the pooled backtest WAPE; the holdout stays untouched for the final check. Rule for every experiment: a variant replaces the default only if it lowers the judged WAPE by more than 0.001 (0.1 WAPE points), otherwise the simpler default is kept. `record()` stores every variant with its numbers and the decision in the experiments table.
""", r'''
EXPERIMENTS = []
MARGIN = 0.001


def run_variant(col, feats, uplift=False, folds=BACKTEST):
    bt[col] = np.float32(np.nan)
    for B in folds:
        out, _ = fit_predict(B, feats, OBJ, ROUNDS, uplift=uplift)
        bt.loc[SCORE_IDX[B], col] = out[ROUNDS]


def judge(cols, mask=None, labels=BT_LABELS):
    d = bt[(mask if mask is not None else True) & bt["fold"].isin(labels)]
    return {c: (wape(d["y"], d[c]), bias(d["y"], d[c]), int(len(d)), float(d["y"].sum())) for c in cols}


def record(experiment, variants, scope, default, mask=None):
    """variants: {label: column}; default: label of the default variant. Returns the chosen label."""
    res = judge(list(variants.values()), mask)
    w0 = res[variants[default]][0]
    best = min(variants, key=lambda v: res[variants[v]][0])
    chosen = best if res[variants[best]][0] < w0 - MARGIN else default
    for v, c in variants.items():
        w, b, n, a = res[c]
        dec = ("kept" if v == chosen else "dropped") + f" (WAPE {w:.4f} vs default {w0:.4f}, diff {w - w0:+.4f})"
        EXPERIMENTS.append({"experiment": experiment, "variant": v, "scope": scope, "folds": ", ".join(BT_LABELS),
                            "WAPE": w, "bias": b, "rows": n, "actual": a, "decision": dec})
    tab = pd.DataFrame(EXPERIMENTS[-len(variants):]).set_index("variant")[["WAPE", "bias", "rows", "decision"]]
    display(tab)
    return chosen


t0 = time.time()
run_variant("f_gbm_uplift", FEATURES, uplift=True)
CH_UPLIFT = record("(a) Possible_Constraint", {"mask (default)": "f_gbm", "x1.28 uplift": "f_gbm_uplift"},
                   "all scored rows", "mask (default)")
ela = bt["Product_Family"] == "Electrical Assemblies"
w_ela = judge(["f_gbm", "f_gbm_uplift"], ela)
print(f"Electrical Assemblies rows only: mask {w_ela['f_gbm'][0]:.4f} (bias {w_ela['f_gbm'][1]:+.4f}), "
      f"uplift {w_ela['f_gbm_uplift'][0]:.4f} (bias {w_ela['f_gbm_uplift'][1]:+.4f}) | {time.time() - t0:.0f}s")
''', heading="## 6. Experiments")
concl("concl_exp_a")

code("exp_macro", """
(b) Macro features. Variant 1 drops all 13 macro columns (the model then relies on demand history and calendar only). Variant 2 keeps the 11 common macro columns but drops the per-family lead (`family_lead_macro`, `family_lead_sign`), whose indicator and lag were chosen in 03_eda on the full history, so inside the folds it is the only feature that has seen the future in its definition. If the lead does not help inside the folds, it should not be trusted for the test window either.
""", r'''
t0 = time.time()
MACRO = GROUPS["macro"]
run_variant("f_gbm_nomacro", [c for c in FEATURES if c not in MACRO])
run_variant("f_gbm_nolead", [c for c in FEATURES if c not in ("family_lead_macro", "family_lead_sign")])
CH_MACRO = record("(b) macro features", {"all macro (default)": "f_gbm", "no macro": "f_gbm_nomacro",
                                         "macro without family lead": "f_gbm_nolead"}, "all scored rows", "all macro (default)")
print("Pooled backtest WAPE by family:")
d = bt[bt["fold"].isin(BT_LABELS)]
display(pd.concat({c: metrics(d, c, "Product_Family")["WAPE"] for c in ["f_gbm", "f_gbm_nomacro", "f_gbm_nolead"]}, axis=1))
print(f"6 fits in {time.time() - t0:.0f}s")
''')
concl("concl_exp_b")

code("exp_year", """
(c) `year` on vs off. The training targets cover 2021 to 2026 and the test targets 2026 to 2028, so a tree split on `year` can only reuse the last year it saw; 04 dropped it by default. The test adds it back.
""", r'''
t0 = time.time()
run_variant("f_gbm_year", FEATURES + ["year"])
CH_YEAR = record("(c) year feature", {"year off (default)": "f_gbm", "year on": "f_gbm_year"}, "all scored rows", "year off (default)")
print("Pooled backtest WAPE by horizon bucket:")
d = bt[bt["fold"].isin(BT_LABELS)]
display(pd.concat({c: metrics(d, c, "h_bucket")["WAPE"] for c in ["f_gbm", "f_gbm_year"]}, axis=1))
print(f"3 fits in {time.time() - t0:.0f}s")
''')
concl("concl_exp_c")

code("exp_ramadan", """
(d) `ramadan_share` on vs off, judged on Middle East & Africa rows (the feature is 0 everywhere else). The Ramadan months move by about 11 days a year, so the effect should show in the months that hold most of Ramadan.
""", r'''
t0 = time.time()
run_variant("f_gbm_noramadan", [c for c in FEATURES if c != "ramadan_share"])
mea = bt["Region"] == "Middle East & Africa"
CH_RAMADAN = record("(d) ramadan_share", {"ramadan on (default)": "f_gbm", "ramadan off": "f_gbm_noramadan"},
                    "Middle East & Africa rows", "ramadan on (default)", mask=mea)
rs = tr.loc[bt.index, "ramadan_share"]
hit = mea & (rs > 0.3)
w_hit = judge(["f_gbm", "f_gbm_noramadan"], hit)
w_all = judge(["f_gbm", "f_gbm_noramadan"])
print(f"MEA rows with ramadan_share > 0.3: {int((hit & bt['fold'].isin(BT_LABELS)).sum()):,} | WAPE on, off: "
      f"{w_hit['f_gbm'][0]:.4f}, {w_hit['f_gbm_noramadan'][0]:.4f} | bias on, off: {w_hit['f_gbm'][1]:+.4f}, {w_hit['f_gbm_noramadan'][1]:+.4f}")
print(f"All rows WAPE on, off: {w_all['f_gbm'][0]:.4f}, {w_all['f_gbm_noramadan'][0]:.4f} | {time.time() - t0:.0f}s")
''')
concl("concl_exp_d")

code("exp_trend", """
(e) Family x powertrain trend term, a post-hoc correction that needs no new fit. At each origin, the trend ratio `r` of a family x powertrain group is the like-for-like change over the last 12 months: the sum of `y_hist` in the 12 months up to the origin divided by the sum in the same series and calendar months one year earlier (cells known in both years only), clipped to 0.8 to 1.2. The GBM forecast of the group is multiplied by `r^(h/12)` (full trend) or `r^(h/24)` (half trend). 03_eda pre-selected Chassis & Structural ICE (about -10% a year in 2023 to 2025), so the decision is taken on those rows; the second table shows the same test for every family x powertrain group, for information only.
""", r'''
pt_map = pd.read_parquet(DATA + "sku_master_clean.parquet", columns=["SKU_ID", "Powertrain_Application"]).set_index("SKU_ID")["Powertrain_Application"]
sid_tab["fp"] = sid_tab["SKU_ID"].map(cm.groupby("SKU_ID")["Product_Family"].first()) + " | " + sid_tab["SKU_ID"].map(pt_map)
fp_codes, fp_names = pd.factorize(sid_tab["fp"])


def fp_ratio(o):
    last, prev = Yh[:, o - 11:o + 1], Yh[:, o - 23:o - 11]
    both = ~np.isnan(last) & ~np.isnan(prev)
    num = np.bincount(fp_codes, weights=np.where(both, last, 0).sum(1), minlength=len(fp_names))
    den = np.bincount(fp_codes, weights=np.where(both, prev, 0).sum(1), minlength=len(fp_names))
    return np.clip(np.where(den > 0, num / den, 1.0), 0.8, 1.2)


bt["fp"] = sid_tab["fp"].to_numpy()[bt["sid"].astype(int)]
bt["trend_r"] = np.nan
CS_ICE = "Chassis & Structural | ICE"
cs_ratio = {}
for B in FOLDS:
    r = fp_ratio(mi_of(B))
    cs_ratio[LAB[B]] = round(float(r[fp_names.get_loc(CS_ICE)]), 3)
    bt.loc[SCORE_IDX[B], "trend_r"] = r[fp_codes[bt.loc[SCORE_IDX[B], "sid"].astype(int)]]
bt["f_gbm_trend"] = (bt["f_gbm"] * bt["trend_r"] ** (bt["h"] / 12)).astype(np.float32)
bt["f_gbm_trend_half"] = (bt["f_gbm"] * bt["trend_r"] ** (bt["h"] / 24)).astype(np.float32)
cs_ice = bt["fp"] == CS_ICE
print("Chassis & Structural ICE trend ratio per fold:", cs_ratio)
CH_TREND = record("(e) Chassis & Structural ICE trend", {"no trend (default)": "f_gbm", "full trend r^(h/12)": "f_gbm_trend",
                                                         "half trend r^(h/24)": "f_gbm_trend_half"},
                  "Chassis & Structural ICE rows", "no trend (default)", mask=cs_ice)
ho = judge(["f_gbm", "f_gbm_trend", "f_gbm_trend_half"], cs_ice, [HO_LABEL])
print("Holdout check on the same rows:", {k: f"WAPE {v[0]:.4f}, bias {v[1]:+.4f}" for k, v in ho.items()})
d = bt[bt["fold"].isin(BT_LABELS)]
allg = pd.DataFrame({c: metrics(d, c, "fp")["WAPE"] for c in ["f_gbm", "f_gbm_trend", "f_gbm_trend_half"]})
allg["actual"] = metrics(d, "f_gbm", "fp")["actual"]
allg["bias_gbm"] = metrics(d, "f_gbm", "fp")["bias"]
display(allg.sort_values("actual", ascending=False))
''')
concl("concl_exp_e")

# ---------------------------------------------------------------------------
code("gbm_final", """
Collect the decisions of (a) to (d) into the final GBM configuration. If any of them changed the default, the combined configuration is refitted on all four folds (`f_gbm_final`); otherwise `f_gbm_final` is `f_gbm`. The trend decision (e) is applied on top as a post-hoc factor. `GBM_CONFIG` is the configuration that the final fit on all data will use.
""", r'''
feats_final = list(FEATURES)
if CH_MACRO == "no macro":
    feats_final = [c for c in feats_final if c not in MACRO]
elif CH_MACRO == "macro without family lead":
    feats_final = [c for c in feats_final if c not in ("family_lead_macro", "family_lead_sign")]
if CH_YEAR == "year on":
    feats_final.append("year")
if CH_RAMADAN == "ramadan off":
    feats_final.remove("ramadan_share")
UPLIFT = CH_UPLIFT == "x1.28 uplift"
TREND = {"no trend (default)": None, "full trend r^(h/12)": 12, "half trend r^(h/24)": 24}[CH_TREND]
changed = feats_final != FEATURES or UPLIFT
if changed:
    t0 = time.time()
    run_variant("f_gbm_final", feats_final, uplift=UPLIFT, folds=FOLDS)
    print(f"Refitted the combined configuration on 4 folds in {time.time() - t0:.0f}s")
else:
    bt["f_gbm_final"] = bt["f_gbm"]
if TREND:
    bt["f_gbm_final"] = np.where(cs_ice, bt["f_gbm_final"] * bt["trend_r"] ** (bt["h"] / TREND), bt["f_gbm_final"]).astype(np.float32)
GBM_CONFIG = {"objective": OBJ, "params": {**BASE_PARAMS, **OBJECTIVES[OBJ]}, "rounds": ROUNDS, "features": feats_final,
              "uplift": UPLIFT, "trend_chassis_ice": TREND}
print({k: v for k, v in GBM_CONFIG.items() if k != "features"})
print(f"Features: {len(feats_final)} | dropped from the 04 list: {sorted(set(FEATURES_ALL) - set(feats_final))}")
display(fold_table(bt, ["f_snaive", "f_ma12", "f_gbm", "f_gbm_final"]))
''')

# ---------------------------------------------------------------------------
code("exp_dormant", """
(f) Dormant series (`dormant = 1`: no order in the 6 months before the origin) and series with `SB_Class_24 = too_few_orders` (fewer than 2 order months in the last 24): zero forecast vs model forecast. `too_few_orders` rows occur in the folds and are judged on their pooled backtest WAPE. No scored fold row is dormant: in the training table `dormant = 1` only occurs at the origins 2021-06 to 2022-09 (where the hidden COVID and shortage months make series look inactive) and 2025-09 to 2026-09. The dormant rule is therefore checked on the 2025-09 to 2026-09 origins with the holdout model (trained on `Date <= 2025-03`, so still no leakage). Their actual demand can be 0, where WAPE is undefined, so the comparison uses the absolute error in units.
""", r'''
bt["f_zero"] = np.float32(0.0)
tfo = bt["SB_Class_24"] == "too_few_orders"
print(f"too_few_orders: {int((tfo & bt['fold'].isin(BT_LABELS)).sum()):,} backtest rows, "
      f"{bt.loc[tfo & bt['fold'].isin(BT_LABELS), 'y'].sum():,.0f} units, {int((tfo & (bt['fold'] == HO_LABEL)).sum()):,} holdout rows")
ch = record("(f) too_few_orders rule", {"model forecast (default)": "f_gbm_final", "zero forecast": "f_zero"}, "too_few_orders rows",
            "model forecast (default)", mask=tfo)
ho = judge(["f_gbm_final", "f_zero"], tfo, [HO_LABEL])
print("  holdout:", {k: f"WAPE {v[0]:.4f}, bias {v[1]:+.4f}" for k, v in ho.items()})
ZERO_RULE = {"too_few_orders": ch == "zero forecast"}
print("Dormant rows per origin in the training table:", tr.loc[tr["dormant"] == 1].groupby("Origin").size().rename(lambda d: f"{d:%Y-%m}").to_dict())
dm = (tr["dormant"] == 1) & (tr["Origin"] > HOLDOUT) & (tr["w_train"] == 1) & tr["y"].notna()
p_dm = booster_ho.predict(tr.loc[dm, FEATURES])
f_dm = np.clip(np.expm1(p_dm) if OBJ == "l2_log1p" else p_dm, 0, None)
a_dm = tr.loc[dm, "y"].to_numpy(float)
err_model, err_zero = np.abs(a_dm - f_dm).sum(), np.abs(a_dm).sum()
print(f"dormant rows at origins 2025-09 to 2026-09: {int(dm.sum())} rows of {tr.loc[dm, ['SKU_ID', 'Region']].drop_duplicates().shape[0]} series, "
      f"actual {a_dm.sum():,.0f} units, model forecast {f_dm.sum():,.1f} units | absolute error model {err_model:,.1f}, zero {err_zero:,.1f}")
ZERO_RULE["dormant"] = bool(err_zero < err_model)
for v, e, fsum in [("model forecast (default)", err_model, f_dm.sum()), ("zero forecast", err_zero, 0.0)]:
    EXPERIMENTS.append({"experiment": "(f) dormant rule", "variant": v, "scope": "dormant rows, origins 2025-09 to 2026-09",
                        "folds": "holdout model", "WAPE": np.nan, "bias": np.nan, "rows": int(dm.sum()), "actual": float(a_dm.sum()),
                        "decision": ("kept" if (v == "zero forecast") == ZERO_RULE["dormant"] else "dropped") +
                        f" (absolute error {e:,.1f} units, forecast {fsum:,.1f} vs actual {a_dm.sum():,.0f})"})
display(pd.DataFrame(EXPERIMENTS[-2:]).set_index("variant")[["rows", "actual", "decision"]])
grp_masks = {"dormant": bt["dormant"] == 1, "too_few_orders": tfo}
print("Zero rules kept:", ZERO_RULE)
''')
concl("concl_exp_f")

code("exp_negative", """
(g) `Was_Negative` and the THM-044 one-off order. 02_cleaning already fixed the choice for the feature tables: the 491 negative cells were made positive (`abs`) and kept, and the THM-044 Latin America 2021-03 order is excluded (hidden from the history features, `w_train = 0` as a target). Changing either would mean rebuilding the 04 tables, so only the scoring side is tested here: the GBM is scored with the `Was_Negative` target cells included (default) and excluded (`mask`), and the THM-044 series is checked separately.
""", r'''
wn = cm.loc[cm["Was_Negative"], ["Date", "SKU_ID", "Region"]].assign(wn=1)
bt["was_negative"] = bt[["Date"] + SERIES].astype({"SKU_ID": str, "Region": str}).merge(wn, on=["Date"] + SERIES, how="left")["wn"].fillna(0).to_numpy()
wnm = bt["was_negative"] == 1
inc, exc = judge(["f_gbm_final"]), judge(["f_gbm_final"], ~wnm)
for lab, r in [("included (abs, default)", inc), ("excluded (mask)", exc)]:
    w, b, n, a = r["f_gbm_final"]
    EXPERIMENTS.append({"experiment": "(g) Was_Negative scoring", "variant": lab, "scope": "all scored rows", "folds": ", ".join(BT_LABELS),
                        "WAPE": w, "bias": b, "rows": n, "actual": a,
                        "decision": "kept abs as in 02_cleaning" if lab.startswith("included") else "not used: changes the score by "
                        f"{w - inc['f_gbm_final'][0]:+.5f} only"})
display(pd.DataFrame(EXPERIMENTS[-2:]).set_index("variant")[["WAPE", "bias", "rows", "actual", "decision"]])
print(f"Was_Negative target cells in the scored rows: {int(wnm.sum())} (backtest {int((wnm & bt['fold'].isin(BT_LABELS)).sum())}), "
      f"{bt.loc[wnm, 'y'].sum():,.0f} units = {bt.loc[wnm, 'y'].sum() / bt['y'].sum() * 100:.2f}% of scored units; "
      f"WAPE on these cells {wape(bt.loc[wnm, 'y'], bt.loc[wnm, 'f_gbm_final']):.4f}")
thm = (bt["SKU_ID"] == "THM-044") & (bt["Region"] == "Latin America")
thm_tr = (tr["SKU_ID"] == "THM-044") & (tr["Region"] == "Latin America")
oneoff_rows = int((thm_tr & (tr["Date"] == "2021-03-01")).sum())
print(f"THM-044 Latin America: {oneoff_rows} training rows target 2021-03 (the first origin is 2021-06); its history features hide "
      f"the order at origins 2021-06 to 2023-02 ({int((thm_tr & (tr['Origin'] <= '2023-02-01')).sum()):,} rows); "
      f"scored rows {int(thm.sum())}, WAPE {wape(bt.loc[thm, 'y'], bt.loc[thm, 'f_gbm_final']):.4f}, "
      f"bias {bias(bt.loc[thm, 'y'], bt.loc[thm, 'f_gbm_final']):+.4f}, series mean demand {bt.loc[thm, 'y'].mean():.1f}")
EXPERIMENTS.append({"experiment": "(g) THM-044 one-off order", "variant": "exclude (02/04 default)", "scope": "THM-044 Latin America rows",
                    "folds": "all 4", "WAPE": wape(bt.loc[thm, "y"], bt.loc[thm, "f_gbm_final"]),
                    "bias": bias(bt.loc[thm, "y"], bt.loc[thm, "f_gbm_final"]), "rows": int(thm.sum()), "actual": float(bt.loc[thm, "y"].sum()),
                    "decision": "kept exclude: no scored target is 2021-03 and the cap variant would need a 04 rebuild"})
''')
concl("concl_exp_g")

code("exp_class", """
(h) Per-class selection. For the intermittent and lumpy classes (`SB_Class_24` at the origin) the GBM is compared with Croston, SBA, TSB and a 50/50 blend of the GBM with the best of the three. The choice is made per class on the pooled backtest WAPE and checked on the holdout.
""", r'''
CLASS_METHOD = {}
for cls in INT_CLASSES:
    mk = bt["SB_Class_24"] == cls
    j = judge(["f_croston", "f_sba", "f_tsb"], mk)
    best_int = min(j, key=lambda c: j[c][0])
    bcol = f"f_blend_{cls}"
    bt[bcol] = np.where(mk, 0.5 * bt["f_gbm_final"] + 0.5 * bt[best_int], np.nan).astype(np.float32)
    variants = {"GBM (default)": "f_gbm_final", "Croston": "f_croston", "SBA": "f_sba", "TSB": "f_tsb",
                f"blend GBM + {best_int[2:]}": bcol}
    print(f"{cls}: {int((mk & bt['fold'].isin(BT_LABELS)).sum()):,} backtest rows, {bt.loc[mk & bt['fold'].isin(BT_LABELS), 'y'].sum():,.0f} units")
    ch = record(f"(h) method for {cls}", variants, f"{cls} rows", "GBM (default)", mask=mk)
    CLASS_METHOD[cls] = variants[ch]
    ho = judge(list(variants.values()), mk, [HO_LABEL])
    print("  holdout WAPE:", {k: round(float(ho[c][0]), 4) for k, c in variants.items()})
print("Method per class:", CLASS_METHOD)
''')
concl("concl_exp_h")

code("final_candidate", """
Assemble the final backtest candidate `f_final` from the decisions: the final GBM, the per-class method from (h) and the zero rules from (f). Then (i): round `f_final` to whole units (the submission must be integers) and measure the effect on WAPE.
""", r'''
bt["f_final"] = bt["f_gbm_final"]
for cls, col in CLASS_METHOD.items():
    mk = bt["SB_Class_24"] == cls
    bt.loc[mk, "f_final"] = bt.loc[mk, col]
for g, use in ZERO_RULE.items():
    if use:
        bt.loc[grp_masks[g], "f_final"] = 0.0
bt["f_final"] = bt["f_final"].astype(np.float32)
bt["f_final_round"] = np.round(bt["f_final"]).astype(np.float32)
r = judge(["f_final", "f_final_round"])
w0 = r["f_final"][0]
for v, c in [("unrounded", "f_final"), ("rounded to integers", "f_final_round")]:
    EXPERIMENTS.append({"experiment": "(i) integer rounding", "variant": v, "scope": "all scored rows", "folds": ", ".join(BT_LABELS),
                        "WAPE": r[c][0], "bias": r[c][1], "rows": r[c][2], "actual": r[c][3],
                        "decision": "reference (model output)" if c == "f_final" else
                        f"kept: the submission must be integers; plain rounding changes WAPE by {r[c][0] - w0:+.5f}"})
display(pd.DataFrame(EXPERIMENTS[-2:]).set_index("variant")[["WAPE", "bias", "rows", "decision"]])
small = bt["f_final"] < 0.5
print(f"Rows rounded down to 0: {int(small.sum()):,} ({small.mean() * 100:.1f}%), their actual units {bt.loc[small, 'y'].sum():,.0f}")
FINAL_MODELS = ["f_snaive", "f_ma12", "f_croston", "f_sba", "f_tsb", "f_gbm", "f_final", "f_final_round"]
print("WAPE per fold:")
display(fold_table(bt, FINAL_MODELS))
print("Bias per fold:")
display(fold_table(bt, FINAL_MODELS, "bias"))
''')
concl("concl_final")

# ---------------------------------------------------------------------------
code("breakdown", """
Where does the final candidate win and lose? Pooled WAPE over all four folds by family, region, horizon bucket and `SB_Class_24`, for the final candidate and both baselines, with a column that flags the groups where a baseline is better. The printed lines repeat the check for each single horizon `h` and each customer, and compare the size of the bias per fold.
""", r'''
LOSSES = {}
for lvl in ["Product_Family", "Region", "h_bucket", "SB_Class_24"]:
    t = pd.concat({m: metrics(bt, m, lvl)["WAPE"] for m in ["f_final", "f_snaive", "f_ma12"]}, axis=1)
    t["bias_final"] = metrics(bt, "f_final", lvl)["bias"]
    t["actual"] = metrics(bt, "f_final", lvl)["actual"]
    t["final_loses"] = t["f_final"] > t[["f_snaive", "f_ma12"]].min(axis=1)
    LOSSES[lvl] = t.index[t["final_loses"]].astype(str).tolist()
    display(t)
print("Groups where a baseline beats the final candidate:", LOSSES)
hl = pd.concat({m: metrics(bt, m, "h")["WAPE"] for m in ["f_final", "f_snaive", "f_ma12"]}, axis=1)
print("Horizons where a baseline beats the final candidate:", hl.index[hl["f_final"] > hl[["f_snaive", "f_ma12"]].min(axis=1)].tolist(),
      f"| final WAPE from {hl['f_final'].min():.4f} (h = {hl['f_final'].idxmin()}) to {hl['f_final'].max():.4f} (h = {hl['f_final'].idxmax()})")
cl = pd.concat({m: metrics(bt, m, "Customer_Name")["WAPE"] for m in ["f_final", "f_snaive", "f_ma12"]}, axis=1)
print("Customers where a baseline beats the final candidate:", cl.index[cl["f_final"] > cl[["f_snaive", "f_ma12"]].min(axis=1)].astype(str).tolist())
fb = fold_table(bt, ["f_final", "f_snaive", "f_ma12"], "bias")
print("Absolute bias per fold (final vs best baseline):",
      {fl: f"{abs(fb.loc['f_final', fl]):.4f} vs {fb.loc[['f_snaive', 'f_ma12'], fl].abs().min():.4f}" for fl in BT_LABELS + [HO_LABEL]})
''', heading="## 7. Breakdown of the final candidate")

code("charts", """
Three charts on all four folds: WAPE by horizon per model, WAPE by family, and the monthly total of actuals and forecasts over the holdout target months (2025-04 to 2026-10).
""", r'''
plot_models = {"f_snaive": "seasonal naive", "f_ma12": "12-month mean", "f_tsb": "TSB", "f_gbm": "GBM", "f_final": "final candidate"}
fig, ax = plt.subplots(figsize=(11, 4.5))
for c, lab in plot_models.items():
    s = metrics(bt, c, "h")["WAPE"]
    ax.plot(s.index, s.values, marker="o", ms=3, label=lab)
ax.set_xlabel("h (months ahead)")
ax.set_ylabel("Pooled WAPE, 4 folds")
ax.set_title("WAPE by horizon")
ax.set_xticks(range(1, 20))
ax.legend()
plt.show()
fam = pd.concat({lab: metrics(bt, c, "Product_Family")["WAPE"] for c, lab in plot_models.items() if c != "f_tsb"}, axis=1)
fam = fam.loc[metrics(bt, "f_final", "Product_Family")["actual"].sort_values(ascending=False).index]
ax = fam.plot.bar(figsize=(12, 4.5), width=0.8)
ax.set_ylabel("Pooled WAPE, 4 folds")
ax.set_title("WAPE by product family")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.show()
ho = bt[bt["fold"] == HO_LABEL].groupby("Date")[["y", "f_snaive", "f_ma12", "f_final"]].sum()
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(ho.index, ho["y"], color="black", lw=2.5, label="actual")
for c in ["f_snaive", "f_ma12", "f_final"]:
    ax.plot(ho.index, ho[c], marker="o", ms=3, label=plot_models[c])
ax.set_ylabel("Units per month (scored rows)")
ax.set_title("Holdout fold (origin 2025-03): monthly totals, actual vs forecast")
ax.legend()
plt.show()
print("Holdout monthly totals: actual", f"{ho['y'].min():,.0f} to {ho['y'].max():,.0f}", "| final forecast",
      f"{ho['f_final'].min():,.0f} to {ho['f_final'].max():,.0f}",
      "| largest monthly miss", f"{(ho['f_final'] - ho['y']).abs().max():,.0f} units in {(ho['f_final'] - ho['y']).abs().idxmax():%Y-%m}")
''')

code("save_backtest", """
Write the backtest outputs for the verifier and the later dashboard: `reports/modeling/backtest_metrics.csv` (model, fold, level, group, WAPE, bias, actual, forecast, rows; folds are the four origins plus `pooled_backtest` and `pooled_all`), `reports/modeling/experiments.csv` (every experiment variant with its numbers and decision), `reports/modeling/gbm_fits.csv` (one line per LightGBM fit with its runtime) and `data/processed/backtest_predictions.parquet` (keys, `y`, groups and every forecast column as float32).
""", r'''
MODELS = ["f_snaive", "f_ma12", "f_croston", "f_sba", "f_tsb", "f_gbm_tweedie", "f_gbm_poisson", "f_gbm_l2_log1p", "f_gbm",
          "f_gbm_final", "f_final", "f_final_round"]
recs = []
for m in MODELS:
    d0 = bt[bt[m].notna()]
    parts = [(fl, g) for fl, g in d0.groupby("fold")] + [("pooled_backtest", d0[d0["fold"].isin(BT_LABELS)])]
    if d0["fold"].nunique() == 4:
        parts.append(("pooled_all", d0))
    for fl, g in parts:
        for lvl in [None] + LEVELS:
            t = metrics(g, m, lvl).reset_index().rename(columns={"index": "group", lvl or "index": "group"})
            t.insert(0, "level", lvl or "overall")
            t.insert(0, "fold", fl)
            t.insert(0, "model", m[2:])
            recs.append(t)
bm = pd.concat(recs, ignore_index=True)
bm["group"] = bm["group"].astype(str)
bm.to_csv(OUT + "backtest_metrics.csv", index=False)
ex = pd.DataFrame(EXPERIMENTS)
ex.to_csv(OUT + "experiments.csv", index=False)
pd.DataFrame(FIT_LOG).to_csv(OUT + "gbm_fits.csv", index=False)
keep = KEYS + ["fold", "y", "Product_Family", "Powertrain_Application", "Customer_Name", "SB_Class_24", "h_bucket", "dormant",
               "was_negative"] + MODELS
bp = bt[keep].copy()
for c in MODELS + ["y"]:
    bp[c] = bp[c].astype(np.float32)
bp.to_parquet(DATA + "backtest_predictions.parquet", index=False)
chk = bm[(bm["model"] == "final") & (bm["fold"] == "pooled_all") & (bm["level"] == "overall")].iloc[0]
assert abs(chk["WAPE"] - wape(bp["y"], bp["f_final"])) < 1e-9
print(f"backtest_metrics.csv: {len(bm):,} rows, {bm['model'].nunique()} models, levels {bm['level'].unique().tolist()}")
print(f"experiments.csv: {len(ex)} rows, {ex['experiment'].nunique()} experiments | gbm_fits.csv: {len(FIT_LOG)} fits, "
      f"{sum(f['seconds'] for f in FIT_LOG):.0f}s of LightGBM in total")
print(f"backtest_predictions.parquet: {len(bp):,} rows x {bp.shape[1]} columns, {os.path.getsize(DATA + 'backtest_predictions.parquet') / 1e6:.2f} MB")
display(ex[["experiment", "variant", "WAPE", "bias", "decision"]])
print(f"Notebook runtime so far: {(time.time() - T_START) / 60:.1f} minutes")
''', heading="## 8. Save the backtest results")
concl("concl_backtest")

# --- FEAT-003 appends the final fit, special cases, quantiles and submission below this line ---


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
