"""Build notebooks/05_modeling.ipynb from cell definitions.

Same pattern as the 04_features builder: each code cell is preceded by a markdown cell with
**Purpose:** and **Result:**. Result text and the Decision cells live in results.py
(RESULTS dict keyed by cell id) so they can be filled in after a first execution.
FEAT-003 appends the final fit, special cases, quantiles and submission after the
"save_backtest" cell (see the marker near the end of this file).

Run from workspace root:
.venv/bin/python .agents/tasks/task-modeling-notebook/build_modeling_notebook.py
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
import json
import os
import re
import shutil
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

code("run_options", """
The knobs to change when you iterate on the model. Edit this cell and re-run the whole notebook (Kernel, Restart and Run All). `RUN_EXPERIMENTS = False` skips the objective and rounds comparison of section 5 (9 fits) and the refits of experiments (a) to (d) (15 fits) and uses the decided defaults (`DEFAULT_OBJ` with `DEFAULT_ROUNDS`, or with the rounds chosen from `ROUND_GRID` when `DEFAULT_ROUNDS` is `None`; mask, all macro, no `year`, `ramadan_share` on). The baselines, Croston/SBA/TSB, the three backtest fits and the holdout fit of the default GBM still run, so every later table, the quantile intervals and the final fit work in both modes. Experiments (e) to (i) need no new fits and always run.

**Rounds.** With `RUN_EXPERIMENTS = True` section 5 trains each objective once per fold with `max(ROUND_GRID)` rounds and scores the forecast after every round count in `ROUND_GRID`, so a longer grid costs one longer fit, not more fits. The chosen count is the smallest one whose pooled backtest WAPE is within `ROUNDS_TOL` of the best; with the default 0 it is simply the best. If the best count is the largest in the grid, the cell says so: extend the grid (for example `list(range(100, 1001, 100))`, or a lower `learning_rate` in `EXTRA_PARAMS` with more rounds). With `RUN_EXPERIMENTS = False` the rounds are `DEFAULT_ROUNDS`; when `DEFAULT_ROUNDS` is `None` they are chosen from `ROUND_GRID` in the same way, with `DEFAULT_OBJ` only (3 fits of `max(ROUND_GRID)` rounds). The holdout fit and, unless `FINAL_ROUNDS` is set, the final fit use the chosen count. `FINAL_ROUNDS` changes only the final fit at 2026-10.

**Model parameters.** `EXTRA_PARAMS` is merged last into the LightGBM parameters of every fit (backtest, holdout and final), so its keys win over the fixed parameters and over the objective settings, including `objective` and `tweedie_variance_power`. An `objective` key replaces the objective of all three candidates in section 5, so set it together with `RUN_EXPERIMENTS = False` (the section 5 table is then a rounds check only). `DEFAULT_OBJ = "l2_log1p"` still trains on `log1p(y)`, whatever `EXTRA_PARAMS` says. Round counts cannot be set in `EXTRA_PARAMS` (an assert stops the cell); use the round settings above.

**Rules and quantiles.** The cold-start base, the Orion factor and the predecessor taper are chosen from data in section 10 when left at `None`; a value set here overrides that choice. The quantile settings are described in section 11.

**Run folders.** Every run writes its files to its own folder `outputs/runs/<RUN_ID>/`: `submission.csv`, `forecast_quantiles.csv`, `backtest_metrics.csv`, `experiments.csv`, `gbm_fits.csv`, `backtest_predictions.parquet` and `settings.json` (the options of this cell, then at the end the choices and key numbers of the run). `RUN_ID` is `RUN_TAG`, or `run_<date>_<time>` when `RUN_TAG` is `None`, so runs never overwrite each other unless you reuse a tag on purpose. Section 15 adds one line per run to `outputs/runs/run_log.csv` and shows all runs side by side. With `PUBLISH = True` the finished run is also copied to the default paths (`outputs/submission.csv`, `outputs/forecast_quantiles.csv`, `reports/modeling/*.csv`, `data/processed/backtest_predictions.parquet`) that the verifier and the pipeline step read; with `False` those keep the last published run.
""", r'''
RUN_EXPERIMENTS = False         # False: 4 backtest fits instead of 25 and the decided defaults below
DEFAULT_OBJ, DEFAULT_ROUNDS = "tweedie", None  # objective and rounds used when RUN_EXPERIMENTS is False; rounds None = chosen from ROUND_GRID
ROUND_GRID = [300, 500, 800, 1200]             # rounds scored in section 5 (always with RUN_EXPERIMENTS True, else when DEFAULT_ROUNDS is None)
ROUNDS_TOL = 0.0                # smallest round count within this pooled WAPE of the best wins (0 = the best), e.g. 0.0002
EXTRA_PARAMS = {"learning_rate": 0.03, "tweedie_variance_power": 1.5}  # merged last into every fit, e.g. {"learning_rate": 0.05} or {"objective": "tweedie", "tweedie_variance_power": 1.5}
FINAL_ROUNDS = None             # rounds of the final fit at 2026-10; None = the rounds chosen in section 5
COLD_BASE = None                # None = chosen by leave-one-pair-out, or "base_plain", "base_taper", "base_family_norm"
ORION_FACTOR = None             # None = calibrated on the Nexon strike, or a multiplier such as 0.5
PRED_TAPER_FACTOR = None        # None = model or historical taper, chosen on the backtest; a number forces factor x 12-month mean
QUANTILE_LEVELS = (0.1, 0.5, 0.9)   # lower, middle (= the point forecast) and upper level
QUANTILE_BINS = 5               # forecast-size bins per horizon bucket for the residual ratios
QUANTILE_FIT = "backtest"       # "backtest" = ratios from the 3 backtest folds (holdout check out of sample), "all" = 4 folds
RUN_TAG = "r5_level"            # folder name of this run under outputs/runs/; None = run_<date>_<time>; a reused tag overwrites that run
PUBLISH = True                  # True: copy the finished run to outputs/, reports/modeling/ and data/processed/ (the default paths)

ROUND_ALIASES = {"num_iterations", "num_iteration", "n_iter", "num_tree", "num_trees", "num_round", "num_rounds", "nrounds",
                 "num_boost_round", "n_estimators", "max_iter", "early_stopping_round", "early_stopping_rounds", "early_stopping",
                 "n_iter_no_change"}
ROUND_GRID = sorted({int(k) for k in ROUND_GRID})
assert DEFAULT_OBJ in ("tweedie", "poisson", "l2_log1p") and (DEFAULT_ROUNDS is None or DEFAULT_ROUNDS > 0)
assert ROUND_GRID and ROUND_GRID[0] > 0 and ROUNDS_TOL >= 0 and (FINAL_ROUNDS is None or FINAL_ROUNDS > 0)
assert isinstance(EXTRA_PARAMS, dict) and not set(EXTRA_PARAMS) & ROUND_ALIASES, \
    "set the rounds with ROUND_GRID, DEFAULT_ROUNDS or FINAL_ROUNDS, not in EXTRA_PARAMS"
assert COLD_BASE in (None, "base_plain", "base_taper", "base_family_norm")
assert len(QUANTILE_LEVELS) == 3 and QUANTILE_LEVELS[1] == 0.5 and QUANTILE_LEVELS[0] < 0.5 < QUANTILE_LEVELS[2]
assert QUANTILE_FIT in ("backtest", "all")
QCOLS = [f"P{round(q * 100)}" for q in QUANTILE_LEVELS]
RUN_ID = RUN_TAG or time.strftime("run_%Y%m%d_%H%M%S")
assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", str(RUN_ID)), "RUN_TAG: letters, digits, '_', '.' and '-' only"
RUNS_DIR = OUTPUTS + "runs/"
RUN_DIR = RUNS_DIR + RUN_ID + "/"
RUN_LOG = RUNS_DIR + "run_log.csv"
os.makedirs(RUN_DIR, exist_ok=True)
SUBMISSION_PATH = RUN_DIR + "submission.csv"
QUANTILES_PATH = RUN_DIR + "forecast_quantiles.csv"
PUBLISH_TO = {"submission.csv": OUTPUTS + "submission.csv", "forecast_quantiles.csv": OUTPUTS + "forecast_quantiles.csv",
              "backtest_metrics.csv": OUT + "backtest_metrics.csv", "experiments.csv": OUT + "experiments.csv",
              "gbm_fits.csv": OUT + "gbm_fits.csv", "backtest_predictions.parquet": DATA + "backtest_predictions.parquet"}
OPTIONS = dict(RUN_EXPERIMENTS=RUN_EXPERIMENTS, DEFAULT_OBJ=DEFAULT_OBJ, DEFAULT_ROUNDS=DEFAULT_ROUNDS, ROUND_GRID=ROUND_GRID,
               ROUNDS_TOL=ROUNDS_TOL, EXTRA_PARAMS=EXTRA_PARAMS, FINAL_ROUNDS=FINAL_ROUNDS, COLD_BASE=COLD_BASE,
               ORION_FACTOR=ORION_FACTOR, PRED_TAPER_FACTOR=PRED_TAPER_FACTOR, QUANTILE_LEVELS=QUANTILE_LEVELS,
               QUANTILE_BINS=QUANTILE_BINS, QUANTILE_FIT=QUANTILE_FIT, RUN_TAG=RUN_TAG, PUBLISH=PUBLISH)


def to_json(o):
    return o.item() if hasattr(o, "item") else str(o)


with open(RUN_DIR + "settings.json", "w", encoding="utf-8", newline="\n") as fh:
    json.dump({"run_id": RUN_ID, "status": "started", "started": time.strftime("%Y-%m-%d %H:%M:%S"), "options": OPTIONS},
              fh, indent=2, default=to_json)
print(OPTIONS)
print(f"Run {RUN_ID}: files go to {RUN_DIR}" + (" and are copied to the default paths at the end (PUBLISH)" if PUBLISH else
                                               " only (PUBLISH is False, the default paths are not touched)"))
''')

code("load", """
Load the 04_features tables and the feature dictionary. The tables are already stored as float32, int8 and category, so the full training table fits in about 300 MB. The model features are all columns that are not keys or targets, plus the horizon `h` and `Region` (both keys, but known for every row). `year` is dropped by default (04 decision, tested in experiment (c)); `SKU_ID` is not a feature, so the model has to learn from the series' history and attributes rather than memorise an ID. The `r5_level` run needs the six group-trend columns of the 04 group `group_trend` (`fr_level_12`, `fr_trend_12_24`, `fam_trend_12_24`, `reg_trend_12_24`, `fr_share_12`, `fr_share_change`); an assert stops the cell if the tables were written by an older 04 run, and then 04_features has to be run first. They enter the model through the dictionary like every other feature group.
""", r'''
tr = pd.read_parquet(DATA + "features_train.parquet")
te = pd.read_parquet(DATA + "features_test.parquet")
fdict = pd.read_csv(FEAT + "feature_dictionary.csv")
GT_COLS = ["fr_level_12", "fr_trend_12_24", "fam_trend_12_24", "reg_trend_12_24", "fr_share_12", "fr_share_change"]
for name, cols in [("features_train", tr.columns), ("features_test", te.columns), ("feature_dictionary.csv", fdict["column"])]:
    miss = [c for c in GT_COLS if c not in set(cols)]
    assert not miss, f"{name} has no group-trend columns {miss}: run 04_features first"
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
assert set(GT_COLS) <= set(FEATURES), "group-trend columns are not model features"
print(f"Model features: {len(FEATURES)} ({len(CATEG)} categorical: {', '.join(CATEG)}), "
      f"including the {len(GT_COLS)} group-trend columns {', '.join(GT_COLS)}")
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
                  "si_famreg_t", "y_same_month", "roll_mean_12", "fam_trend_12_24", "fr_trend_12_24"]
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
The main model: one global LightGBM on the direct design (one row per origin, series and target month, `h` as a feature). Training rows are the rows with `Date <= B`, `w_train == 1` and known `y`; all weights are then 1. Fixed hyperparameters: learning rate 0.1 (the current run options lower it to 0.03 through `EXTRA_PARAMS`), 63 leaves, at least 200 rows per leaf, 80% of features per tree, 80% bagging, L2 penalty 1, 127 bins, seed 0, 8 threads, and LightGBM's `deterministic` mode with column-wise histograms (without it, two runs with 8 threads differed in the fourth decimal of WAPE). Three objectives are compared: **Tweedie** (variance power 1.3, a log-link model for zero-heavy counts), **Poisson**, and **L2 on log1p(y)** (back-transformed with `expm1`). Each objective is trained once per backtest fold with `max(ROUND_GRID)` rounds, and the forecasts after each round count in `ROUND_GRID` (with the current run options 300, 500, 800 and 1200; the baseline run used 100 to 300 in steps of 50) are scored, so the number of rounds is chosen on the backtest folds without extra fits: the smallest count within `ROUNDS_TOL` of the best pooled WAPE of the best objective. A note is printed when that count is the top of the grid, because more rounds might then help. Every fit uses `gbm_params(obj)`: the fixed parameters, then the objective settings, then `EXTRA_PARAMS`, so the run options win. The holdout is not used here. To keep the notebook short, this comparison runs on the three backtest folds only (9 fits). With `RUN_EXPERIMENTS = False` only `DEFAULT_OBJ` is fitted (3 fits): with `DEFAULT_ROUNDS` and a one-row table, or, when `DEFAULT_ROUNDS` is `None`, with `max(ROUND_GRID)` rounds and one row per round count, from which the rounds are chosen as above.
""", r'''
BASE_PARAMS = dict(learning_rate=0.1, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
                   bagging_freq=1, lambda_l2=1.0, max_bin=127, seed=SEED, num_threads=NUM_THREADS, deterministic=True,
                   force_col_wise=True, verbose=-1)
OBJECTIVES = {"tweedie": {"objective": "tweedie", "tweedie_variance_power": 1.3},
              "poisson": {"objective": "poisson"},
              "l2_log1p": {"objective": "regression"}}


def gbm_params(obj):
    """LightGBM parameters of one fit: fixed parameters, then the objective, then EXTRA_PARAMS (the run options win)."""
    return {**BASE_PARAMS, **OBJECTIVES[obj], **EXTRA_PARAMS}


pc = pd.read_parquet(DATA + "features_pc_uplift.parquet")
pc_tr = pc[pc["Origin"] < TEST_ORIGIN]
ELA_IDX = tr.index[tr["Product_Family"] == "Electrical Assemblies"]
assert len(ELA_IDX) == len(pc_tr) and (tr.loc[ELA_IDX, "h"].to_numpy() == pc_tr["h"].to_numpy()).all()
assert (tr.loc[ELA_IDX, "SKU_ID"].astype(str).to_numpy() == pc_tr["SKU_ID"].astype(str).to_numpy()).all()
assert (tr.loc[ELA_IDX, "Date"].to_numpy() == pc_tr["Date"].to_numpy()).all()
pc_tr = pc_tr.set_axis(ELA_IDX)
PC_COLS = [c for c in pc.columns if c not in KEYS]
# reg_trend_12_24 is not in the uplift table (04 keeps the mask value, a region total also holds the other families)
assert set(GT_COLS) - {"reg_trend_12_24"} <= set(PC_COLS) and "reg_trend_12_24" not in PC_COLS, \
    "features_pc_uplift is from an older 04 run: run 04_features first"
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
    booster = lgb.train(gbm_params(obj), ds, rounds)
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
OBJ_RUN = list(OBJECTIVES) if RUN_EXPERIMENTS else [DEFAULT_OBJ]
CHECK_RUN = ROUND_GRID if RUN_EXPERIMENTS or DEFAULT_ROUNDS is None else [DEFAULT_ROUNDS]
if "objective" in EXTRA_PARAMS and len(OBJ_RUN) > 1:
    print(f"Note: EXTRA_PARAMS sets objective = {EXTRA_PARAMS['objective']!r} for all candidates, so the objective rows below differ "
          "only by the log1p target of l2_log1p; set RUN_EXPERIMENTS = False to test an objective change.")
obj_pred = {}
for obj in OBJ_RUN:
    for B in BACKTEST:
        out, _ = fit_predict(B, FEATURES, obj, max(CHECK_RUN), check=CHECK_RUN)
        for k, p in out.items():
            obj_pred[(obj, k, B)] = p
bsel = bt["fold"].isin(BT_LABELS)
yb = np.concatenate([bt.loc[SCORE_IDX[B], "y"].to_numpy() for B in BACKTEST])
rows = []
for obj in OBJ_RUN:
    for k in CHECK_RUN:
        fb = np.concatenate([obj_pred[(obj, k, B)] for B in BACKTEST])
        r = {"objective": obj, "rounds": k, "WAPE_pooled_backtest": wape(yb, fb), "bias_pooled_backtest": bias(yb, fb)}
        r.update({LAB[B]: wape(bt.loc[SCORE_IDX[B], "y"], obj_pred[(obj, k, B)]) for B in BACKTEST})
        rows.append(r)
obj_tab = pd.DataFrame(rows)
display(obj_tab.set_index(["objective", "rounds"]))


def pick_rounds(g):
    """Smallest round count whose pooled backtest WAPE is within ROUNDS_TOL of the best of this objective."""
    return int(g.loc[g["WAPE_pooled_backtest"] <= g["WAPE_pooled_backtest"].min() + ROUNDS_TOL, "rounds"].min())


OBJ = obj_tab.loc[obj_tab["WAPE_pooled_backtest"].idxmin(), "objective"]
ROUNDS = pick_rounds(obj_tab[obj_tab["objective"] == OBJ])
best = obj_tab[(obj_tab["objective"] == OBJ) & (obj_tab["rounds"] == ROUNDS)].iloc[0]
for obj in OBJ_RUN:
    k_best = pick_rounds(obj_tab[obj_tab["objective"] == obj])
    bt[f"f_gbm_{obj}"] = np.float32(np.nan)
    for B in BACKTEST:
        bt.loc[SCORE_IDX[B], f"f_gbm_{obj}"] = obj_pred[(obj, k_best, B)]
print(f"Chosen: objective {OBJ}, {ROUNDS} rounds (pooled backtest WAPE {best['WAPE_pooled_backtest']:.4f}, "
      f"bias {best['bias_pooled_backtest']:+.4f}) | {len(OBJ_RUN) * len(BACKTEST)} fits in {time.time() - t0:.0f}s"
      + ("" if RUN_EXPERIMENTS else " | RUN_EXPERIMENTS is False: default objective, no objective comparison, "
         + ("rounds chosen from ROUND_GRID" if DEFAULT_ROUNDS is None else "rounds DEFAULT_ROUNDS")))
print("Effective LightGBM parameters of the chosen objective:", gbm_params(OBJ))
if len(CHECK_RUN) > 1 and ROUNDS == max(CHECK_RUN):
    print(f"Note: {ROUNDS} is the largest count in ROUND_GRID, so more rounds may still help. Extend ROUND_GRID in the run options "
          "(for example list(range(100, 1001, 100))) to check.")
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
Experiments (a) to (e) change the GBM's training data or features, so each needs new fits. To bound the runtime they run on the three backtest folds only (3 fits per variant) with the chosen objective and rounds, and they are judged on the pooled backtest WAPE; the holdout stays untouched for the final check. Rule for every experiment: a variant replaces the default only if it lowers the judged WAPE by more than 0.001 (0.1 WAPE points), otherwise the simpler default is kept. `record()` stores every variant with its numbers and the decision in the experiments table. With `RUN_EXPERIMENTS = False` the fits of (a) to (d) are skipped and each of them keeps its default.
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
if RUN_EXPERIMENTS:
    run_variant("f_gbm_uplift", FEATURES, uplift=True)
    CH_UPLIFT = record("(a) Possible_Constraint", {"mask (default)": "f_gbm", "x1.28 uplift": "f_gbm_uplift"},
                       "all scored rows", "mask (default)")
    ela = bt["Product_Family"] == "Electrical Assemblies"
    w_ela = judge(["f_gbm", "f_gbm_uplift"], ela)
    print(f"Electrical Assemblies rows only: mask {w_ela['f_gbm'][0]:.4f} (bias {w_ela['f_gbm'][1]:+.4f}), "
          f"uplift {w_ela['f_gbm_uplift'][0]:.4f} (bias {w_ela['f_gbm_uplift'][1]:+.4f}) | {time.time() - t0:.0f}s")
else:
    CH_UPLIFT = "mask (default)"
    print("RUN_EXPERIMENTS is False: experiment (a) skipped, using the mask (default).")
''', heading="## 6. Experiments")
concl("concl_exp_a")

code("exp_macro", """
(b) Macro features. Variant 1 drops all 13 macro columns (the model then relies on demand history and calendar only). Variant 2 keeps the 11 common macro columns but drops the per-family lead (`family_lead_macro`, `family_lead_sign`), whose indicator and lag were chosen in 03_eda on the full history, so inside the folds it is the only feature that has seen the future in its definition. If the lead does not help inside the folds, it should not be trusted for the test window either.
""", r'''
t0 = time.time()
MACRO = GROUPS["macro"]
if RUN_EXPERIMENTS:
    run_variant("f_gbm_nomacro", [c for c in FEATURES if c not in MACRO])
    run_variant("f_gbm_nolead", [c for c in FEATURES if c not in ("family_lead_macro", "family_lead_sign")])
    CH_MACRO = record("(b) macro features", {"all macro (default)": "f_gbm", "no macro": "f_gbm_nomacro",
                                             "macro without family lead": "f_gbm_nolead"}, "all scored rows", "all macro (default)")
    print("Pooled backtest WAPE by family:")
    d = bt[bt["fold"].isin(BT_LABELS)]
    display(pd.concat({c: metrics(d, c, "Product_Family")["WAPE"] for c in ["f_gbm", "f_gbm_nomacro", "f_gbm_nolead"]}, axis=1))
    print(f"6 fits in {time.time() - t0:.0f}s")
else:
    CH_MACRO = "all macro (default)"
    print("RUN_EXPERIMENTS is False: experiment (b) skipped, keeping all macro features (default).")
''')
concl("concl_exp_b")

code("exp_year", """
(c) `year` on vs off. The training targets cover 2021 to 2026 and the test targets 2026 to 2028, so a tree split on `year` can only reuse the last year it saw; 04 dropped it by default. The test adds it back.
""", r'''
t0 = time.time()
if RUN_EXPERIMENTS:
    run_variant("f_gbm_year", FEATURES + ["year"])
    CH_YEAR = record("(c) year feature", {"year off (default)": "f_gbm", "year on": "f_gbm_year"}, "all scored rows", "year off (default)")
    print("Pooled backtest WAPE by horizon bucket:")
    d = bt[bt["fold"].isin(BT_LABELS)]
    display(pd.concat({c: metrics(d, c, "h_bucket")["WAPE"] for c in ["f_gbm", "f_gbm_year"]}, axis=1))
    print(f"3 fits in {time.time() - t0:.0f}s")
else:
    CH_YEAR = "year off (default)"
    print("RUN_EXPERIMENTS is False: experiment (c) skipped, year stays off (default).")
''')
concl("concl_exp_c")

code("exp_ramadan", """
(d) `ramadan_share` on vs off, judged on Middle East & Africa rows (the feature is 0 everywhere else). The Ramadan months move by about 11 days a year, so the effect should show in the months that hold most of Ramadan.
""", r'''
t0 = time.time()
if RUN_EXPERIMENTS:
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
else:
    CH_RAMADAN = "ramadan on (default)"
    print("RUN_EXPERIMENTS is False: experiment (d) skipped, ramadan_share stays on (default).")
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
Collect the decisions of (a) to (d) into the final GBM configuration. If any of them changed the default, the combined configuration is refitted on all four folds (`f_gbm_final`); otherwise `f_gbm_final` is `f_gbm`. The trend decision (e) is applied on top as a post-hoc factor. `GBM_CONFIG` is the configuration that the final fit on all data will use; its `params` are `gbm_params(OBJ)`, so they include `EXTRA_PARAMS`.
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
GBM_CONFIG = {"objective": OBJ, "params": gbm_params(OBJ), "rounds": ROUNDS, "features": feats_final,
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
CLASS_METHOD, BLEND_WITH = {}, {}
for cls in INT_CLASSES:
    mk = bt["SB_Class_24"] == cls
    j = judge(["f_croston", "f_sba", "f_tsb"], mk)
    best_int = min(j, key=lambda c: j[c][0])
    BLEND_WITH[cls] = best_int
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

code("bias_drift", """
Where does the bias of the final candidate come from? Bias is (forecast - actual) / actual, so a positive value is an over-forecast and a negative value an under-forecast. In `r3_tweedie` the rounded final candidate under-forecast the three backtest folds by 6.7% and over-forecast the holdout by 6.6%, so the sign flips between the folds. This cell splits that bias by fold and group: (1) the bias of `f_final` per fold x `Product_Family` (with `pooled_backtest`) and the actual units behind it; (2) each family's contribution to its fold's bias, (forecast - actual of the family) / actual of the whole fold, so the contributions of a fold add up to the fold bias, with the families that carry most of it; (3) the same bias tables per fold x `Region` and per fold x horizon bucket; (4) the seasonal naive bias per fold next to the final one: if the baseline, which only copies last year, drifts the same way, the market moved after the origin; (5) the realised and the forecast growth over the 12-month level per fold x family, `sum(y) / sum(roll_mean_12 x si_famreg_t)` and `sum(f_final) / sum(roll_mean_12 x si_famreg_t)` on the rows where both are known, next to the mean `fam_trend_12_24` at the origin (the 04 check found that group trends tend to revert while overall demand grows by about 1.1x the 12-month level); (6) a heatmap of the fold x family bias. The tables are kept in `DRIFT` for later cells; nothing is written to disk.
""", r'''
DRIFT = {}
FOLD_COLS = BT_LABELS + [HO_LABEL]
in_bt = bt["fold"].isin(BT_LABELS)


def bias_pivot(fcol, lvl):
    """Bias of fcol per group (rows) and fold (columns), plus the pooled backtest folds."""
    t = {fl: metrics(bt[bt["fold"] == fl], fcol, lvl)["bias"] for fl in FOLD_COLS}
    t["pooled_backtest"] = metrics(bt[in_bt], fcol, lvl)["bias"]
    return pd.DataFrame(t)


def contrib_pivot(fcol, lvl):
    """(forecast - actual) of each group / actual of its whole fold; a column sums to the fold bias."""
    t = {}
    for fl, d in [(fl, bt[bt["fold"] == fl]) for fl in FOLD_COLS] + [("pooled_backtest", bt[in_bt])]:
        g = metrics(d, fcol, lvl)
        t[fl] = (g["forecast"] - g["actual"]) / d["y"].sum()
    return pd.DataFrame(t)


# (1) and (2) per family
DRIFT["bias_family"] = bias_pivot("f_final", "Product_Family")
DRIFT["units_family"] = bt.pivot_table(index="Product_Family", columns="fold", values="y", aggfunc="sum", observed=True)[FOLD_COLS]
DRIFT["contrib_family"] = contrib_pivot("f_final", "Product_Family")
fold_bias = fold_table(bt, ["f_final", "f_snaive"], "bias")
for fl in FOLD_COLS + ["pooled_backtest"]:
    assert abs(DRIFT["contrib_family"][fl].sum() - fold_bias.loc["f_final", fl]) < 1e-6, f"contributions do not add up in {fl}"
print("Bias of the final candidate per family and fold (positive = over-forecast):")
display(DRIFT["bias_family"])
print("Actual units per family and fold:")
display(DRIFT["units_family"].round(0).astype("int64"))
print("Contribution of each family to its fold's bias (a column sums to the fold bias in the last row):")
display(pd.concat([DRIFT["contrib_family"], DRIFT["contrib_family"].sum().to_frame("fold bias").T]))
for fl in FOLD_COLS + ["pooled_backtest"]:
    c, tot = DRIFT["contrib_family"][fl], fold_bias.loc["f_final", fl]
    top = c[np.sign(c) == np.sign(tot)].sort_values(key=lambda s: -s.abs()).head(2)
    print(f"{fl}: fold bias {tot:+.4f}; {int((np.sign(c) == np.sign(tot)).sum())} of {len(c)} families have the same sign; "
          f"largest: " + ", ".join(f"{k} {v:+.4f}" for k, v in top.items()) + f" (together {top.sum() / tot * 100:.0f}% of the fold bias)")

# (3) per region and horizon bucket
DRIFT["bias_region"] = bias_pivot("f_final", "Region")
DRIFT["contrib_region"] = contrib_pivot("f_final", "Region")
DRIFT["bias_h_bucket"] = bias_pivot("f_final", "h_bucket")
DRIFT["contrib_h_bucket"] = contrib_pivot("f_final", "h_bucket")
print("Bias per region and fold:")
display(DRIFT["bias_region"])
print("Bias per horizon bucket and fold:")
display(DRIFT["bias_h_bucket"])
print("Contribution of each horizon bucket to its fold's bias:")
display(DRIFT["contrib_h_bucket"])

# (4) seasonal naive next to the final candidate
DRIFT["bias_fold"] = fold_bias.T[["f_final", "f_snaive"]]
DRIFT["bias_fold"]["same_sign"] = np.sign(DRIFT["bias_fold"]["f_final"]) == np.sign(DRIFT["bias_fold"]["f_snaive"])
print("Bias per fold, final candidate vs seasonal naive:")
display(DRIFT["bias_fold"])
DRIFT["bias_family_snaive"] = bias_pivot("f_snaive", "Product_Family")
print("Seasonal naive bias per family and fold:")
display(DRIFT["bias_family_snaive"])

# (5) realised vs forecast growth over the 12-month level
known = bt["roll_mean_12"].notna() & bt["si_famreg_t"].notna()
gb = bt[known].assign(level=lambda d: d["roll_mean_12"].astype(float) * d["si_famreg_t"].astype(float))
grp = gb.groupby(["fold", "Product_Family"], observed=True)
growth = pd.DataFrame({"realised": grp["y"].sum() / grp["level"].sum(), "forecast": grp["f_final"].sum() / grp["level"].sum(),
                       "snaive": grp["f_snaive"].sum() / grp["level"].sum(), "fam_trend_12_24": grp["fam_trend_12_24"].mean(),
                       "units_covered": grp["y"].sum() / bt.groupby(["fold", "Product_Family"], observed=True)["y"].sum()})
growth["gap"] = growth["forecast"] - growth["realised"]
DRIFT["growth_family"] = growth
gf = gb.groupby("fold")
DRIFT["growth_fold"] = pd.DataFrame({"realised": gf["y"].sum() / gf["level"].sum(), "forecast": gf["f_final"].sum() / gf["level"].sum(),
                                     "snaive": gf["f_snaive"].sum() / gf["level"].sum()}).loc[FOLD_COLS]
print("Growth over the 12-month level (sum of y or forecast / sum of roll_mean_12 x si_famreg_t), per fold:")
display(DRIFT["growth_fold"])
print("Per fold and family, with the mean fam_trend_12_24 at the origin and the share of units on rows with a known level:")
display(growth)
ok = growth[["fam_trend_12_24", "realised", "gap"]].dropna()
print(f"Across {len(ok)} fold x family cells: corr(fam_trend_12_24, realised growth) = {ok['fam_trend_12_24'].corr(ok['realised']):+.3f}, "
      f"corr(fam_trend_12_24, forecast - realised) = {ok['fam_trend_12_24'].corr(ok['gap']):+.3f}")

# (6) heatmap of the fold x family bias
fig, ax = plt.subplots(figsize=(9, 4.5))
sns.heatmap(DRIFT["bias_family"], center=0, cmap="RdBu_r", annot=True, fmt="+.3f", ax=ax, cbar_kws={"label": "bias"})
ax.set_title("Bias of the final candidate by family and fold (positive = over-forecast)")
ax.set_xlabel("fold")
ax.set_ylabel("")
plt.tight_layout()
plt.show()
''')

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
Write the backtest outputs for the verifier and the later dashboard into this run's folder `RUN_DIR`: `backtest_metrics.csv` (model, fold, level, group, WAPE, bias, actual, forecast, rows; folds are the four origins plus `pooled_backtest` and `pooled_all`), `experiments.csv` (every experiment variant with its numbers and decision), `gbm_fits.csv` (one line per LightGBM fit with its runtime; section 15 rewrites it with the final fit added) and `backtest_predictions.parquet` (keys, `y`, groups and every forecast column as float32). Section 15 copies them to `reports/modeling/` and `data/processed/` when `PUBLISH` is True.
""", r'''
MODELS = ["f_snaive", "f_ma12", "f_croston", "f_sba", "f_tsb", "f_gbm_tweedie", "f_gbm_poisson", "f_gbm_l2_log1p", "f_gbm",
          "f_gbm_final", "f_final", "f_final_round"]
MODELS = [m for m in MODELS if m in bt.columns]  # the objective columns other than DEFAULT_OBJ exist only with RUN_EXPERIMENTS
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
bm.to_csv(RUN_DIR + "backtest_metrics.csv", index=False, lineterminator="\n")
ex = pd.DataFrame(EXPERIMENTS)
ex.to_csv(RUN_DIR + "experiments.csv", index=False, lineterminator="\n")
pd.DataFrame(FIT_LOG).to_csv(RUN_DIR + "gbm_fits.csv", index=False, lineterminator="\n")
keep = KEYS + ["fold", "y", "Product_Family", "Powertrain_Application", "Customer_Name", "SB_Class_24", "h_bucket", "dormant",
               "was_negative"] + MODELS
bp = bt[keep].copy()
for c in MODELS + ["y"]:
    bp[c] = bp[c].astype(np.float32)
bp.to_parquet(RUN_DIR + "backtest_predictions.parquet", index=False)
chk = bm[(bm["model"] == "final") & (bm["fold"] == "pooled_all") & (bm["level"] == "overall")].iloc[0]
assert abs(chk["WAPE"] - wape(bp["y"], bp["f_final"])) < 1e-9
print(f"backtest_metrics.csv: {len(bm):,} rows, {bm['model'].nunique()} models, levels {bm['level'].unique().tolist()}")
print(f"experiments.csv: {len(ex)} rows, {ex['experiment'].nunique()} experiments | gbm_fits.csv: {len(FIT_LOG)} fits, "
      f"{sum(f['seconds'] for f in FIT_LOG):.0f}s of LightGBM in total")
print(f"backtest_predictions.parquet: {len(bp):,} rows x {bp.shape[1]} columns, {os.path.getsize(RUN_DIR + 'backtest_predictions.parquet') / 1e6:.2f} MB")
display(ex[["experiment", "variant", "WAPE", "bias", "decision"]])
print(f"Notebook runtime so far: {(time.time() - T_START) / 60:.1f} minutes")
''', heading="## 8. Save the backtest results")
concl("concl_backtest")

# --- FEAT-003 appends the final fit, special cases, quantiles and submission below this line ---

# ---------------------------------------------------------------------------
code("final_fit", """
Train the final model with `GBM_CONFIG` (objective, parameters including `EXTRA_PARAMS`, features, uplift and trend choice) on every training row with `w_train == 1` and known `y`, which are all target months up to 2026-10 (22 origins), and predict the 58,219 test rows at origin 2026-10 in `test.csv` order. The number of rounds is `FINAL_ROUNDS` or, when that is `None`, the rounds chosen in section 5. If the uplift variant won in (a), the Electrical Assemblies history columns of the test rows are swapped in from `features_pc_uplift.parquet` by key, as in the backtest. The forecast is clipped at 0, multiplied by the Chassis & Structural ICE trend factor if (e) kept it, and replaced by Croston, SBA, TSB or the blend for a class where (h) chose one (computed at origin 2026-10 with the same functions and settings as in section 4). `fc` holds one row per test row with the model forecast `f_model`; the rules of section 10 then edit the column `f`. The printed tables give the forecast by calendar year next to the actual demand of earlier years (units per month, because the years are not complete).
""", r'''
import gc

t0 = time.time()
F_FINAL, UP = GBM_CONFIG["features"], GBM_CONFIG["uplift"]
R_FINAL = int(FINAL_ROUNDS or GBM_CONFIG["rounds"])
assert len(te) == 58_219 and (te["Origin"] == TEST_ORIGIN).all(), "the test table must be the 2026-10 origin"
m_fit = train_mask(TEST_ORIGIN, "w_train_pc", "y_pc_uplift") if UP else train_mask(TEST_ORIGIN)
idx_fit = tr.index[m_fit]
assert tr.loc[idx_fit, "Date"].max() <= TEST_ORIGIN, "training row after the test origin"
y_fit = tr.loc[idx_fit, "y_pc_uplift" if UP else "y"].to_numpy(np.float64)
ds = lgb.Dataset(design(idx_fit, F_FINAL, UP), np.log1p(y_fit) if GBM_CONFIG["objective"] == "l2_log1p" else y_fit,
                 categorical_feature=[c for c in F_FINAL if c in CATEG])
booster_final = lgb.train(GBM_CONFIG["params"], ds, R_FINAL)
del ds, y_fit
gc.collect()
FINAL_FIT = {"train_rows": len(idx_fit), "train_origins": int(tr.loc[idx_fit, "Origin"].nunique()),
             "last_train_date": f"{tr.loc[idx_fit, 'Date'].max():%Y-%m}", "rounds": R_FINAL, "features": len(F_FINAL),
             "lgb_objective": booster_final.params.get("objective"), "seconds": round(time.time() - t0, 1)}
FIT_LOG.append({"fold": "final 2026-10", "objective": GBM_CONFIG["objective"], "rounds": R_FINAL, "uplift": UP,
                "features": len(F_FINAL), "train_rows": len(idx_fit), "seconds": FINAL_FIT["seconds"]})
print("Final fit:", FINAL_FIT)

X_te = te[F_FINAL].copy()
if UP:
    pc_te = pc[pc["Origin"] == TEST_ORIGIN].reset_index(drop=True)
    kk = lambda d: d[KEYS].astype({"SKU_ID": str, "Region": str})
    pos = kk(te).merge(kk(pc_te).assign(_r=np.arange(len(pc_te))), on=KEYS, how="left")["_r"].to_numpy()
    hit = ~np.isnan(pos)
    assert hit.sum() == len(pc_te) == int((te["Product_Family"] == "Electrical Assemblies").sum())
    for c in PC_COLS:
        if c in F_FINAL:
            X_te.loc[X_te.index[hit], c] = pc_te[c].to_numpy()[pos[hit].astype(int)]
    print(f"Uplift: swapped {len([c for c in PC_COLS if c in F_FINAL])} history columns on {int(hit.sum()):,} Electrical Assemblies test rows")
p_te = booster_final.predict(X_te)
del X_te
gc.collect()
FC_COLS = ["Date", "SKU_ID", "Region", "h", "Product_Family", "Customer_Name", "Sales_Channel", "Powertrain_Application", "SB_Class_24"]
fc = te[FC_COLS].copy()
for c in FC_COLS:
    if c not in ("Date", "h"):
        fc[c] = fc[c].astype(str)
fc["f_model"] = np.clip(np.expm1(p_te) if GBM_CONFIG["objective"] == "l2_log1p" else p_te, 0, None)

if GBM_CONFIG["trend_chassis_ice"]:
    r_cs = float(fp_ratio(mi_of(TEST_ORIGIN))[fp_names.get_loc(CS_ICE)])
    cs_te = ((fc["Product_Family"] + " | " + fc["Powertrain_Application"]) == CS_ICE).to_numpy()
    fc.loc[cs_te, "f_model"] *= r_cs ** (fc.loc[cs_te, "h"] / GBM_CONFIG["trend_chassis_ice"])
    print(f"Chassis & Structural ICE trend: ratio {r_cs:.3f} at 2026-10 applied to {int(cs_te.sum()):,} rows")

sid_str = sid_tab[SERIES + ["sid"]].astype({"SKU_ID": str, "Region": str})
te_sid = fc[SERIES].merge(sid_str, on=SERIES, how="left")["sid"].to_numpy(float)


def int_forecast_test(col):
    """Croston, SBA or TSB at origin 2026-10 with the alpha and variant chosen in section 4 (0 for series without history)."""
    meth = col[2:]
    a, seas = INT_CHOICE[meth]
    o = mi_of(TEST_ORIGIN)
    v = croston(Yh, o, a) if meth in ("croston", "sba") else tsb(Yh, o, a)
    if meth == "sba":
        v = v * (1 - a / 2)
    v = np.where(np.isnan(te_sid), 0.0, v[np.nan_to_num(te_sid).astype(int)])
    return v * (te["si_famreg_t"].fillna(1.0).to_numpy() if seas == "seasonal" else 1.0)


for cls, col in CLASS_METHOD.items():
    if col == "f_gbm_final":
        continue
    mk = (fc["SB_Class_24"] == cls).to_numpy()
    alt = 0.5 * fc["f_model"].to_numpy() + 0.5 * int_forecast_test(BLEND_WITH[cls]) if col.startswith("f_blend") else int_forecast_test(col)
    fc.loc[mk, "f_model"] = alt[mk]
    print(f"{cls}: {int(mk.sum()):,} test rows forecast with {col[2:]}")
print("Method per class:", CLASS_METHOD)
fc["f"] = fc["f_model"].astype(float)
fc["rule"] = "model"
assert fc["f"].notna().all() and (fc["f"] >= 0).all()

yr = fc.assign(year=fc["Date"].dt.year).groupby("year").agg(months=("Date", "nunique"), forecast=("f", "sum"))
yr["per_month"] = yr["forecast"] / yr["months"]
act = cm.assign(year=cm["Date"].dt.year).groupby("year").agg(months=("Date", "nunique"), actual=("y", "sum"))
act["per_month"] = act["actual"] / act["months"]
print("Actual demand per calendar year (clean_monthly):")
display(act.loc[2023:])
print("Model forecast per calendar year (before the rules of section 10):")
display(yr)
imp_f = pd.Series(booster_final.feature_importance("gain"), index=booster_final.feature_name()).sort_values(ascending=False)
print("Top 10 features by gain share:", (imp_f / imp_f.sum()).head(10).round(3).to_dict())
print(f"Test rows {len(fc):,}, series {fc[SERIES].drop_duplicates().shape[0]:,}, model total {fc['f'].sum():,.0f} units | "
      f"cell time {time.time() - t0:.0f}s")
''', heading="## 9. Final fit at origin 2026-10")

# ---------------------------------------------------------------------------
code("adj_eol", """
Section 10 applies the business rules that the model cannot learn, one cell per rule, in this order: EOL, cold start, predecessor taper, Orion shutdown, dormant series, back-orders. Each rule changes the column `f` on its rows and appends a line to `ADJUSTMENTS` (rows, series, units before and after). Rule 1: the 156 test rows after the `EOL_Date` of `PTC-005` (2027-05), `PMP-003` (2027-08) and `THM-001` (2027-12) are set to 0 (`after_eol == 1`), because a discontinued SKU cannot be sold.
""", r'''
ADJUSTMENTS = []


def adjust(rule, mask, new, note=""):
    mask = np.asarray(mask, bool)
    before = float(fc.loc[mask, "f"].sum())
    fc.loc[mask, "f"] = np.asarray(new, float)[mask] if np.ndim(new) else float(new)
    after = float(fc.loc[mask, "f"].sum())
    fc.loc[mask, "rule"] = rule
    ADJUSTMENTS.append({"rule": rule, "rows": int(mask.sum()), "series": int(fc.loc[mask, SERIES].drop_duplicates().shape[0]),
                        "units_before": before, "units_after": after, "change": after - before, "note": note})
    print(f"{rule}: {int(mask.sum())} rows of {ADJUSTMENTS[-1]['series']} series, units {before:,.1f} -> {after:,.1f} "
          f"({after - before:+,.1f})")


eol = (te["after_eol"] == 1).to_numpy()
assert eol.sum() == 156, int(eol.sum())
display(fc[eol].groupby("SKU_ID").agg(rows=("f", "size"), series=("Region", "nunique"), first_month=("Date", "min"),
                                       model_units=("f", "sum")))
adjust("EOL zero", eol, 0.0, "after_eol == 1")
assert (fc.loc[eol, "f"] == 0).all()
''', heading="## 10. Rule-based adjustments")

code("cold_lopo", """
Rule 2, part 1: choose the cold-start base. The 10 new series (`SB_Class_24 == no_history`: `PMP-020` 4 series from 2027-06, `PTC-029` 3 from 2027-03, `THM-012` 3 from 2027-10) are forecast as `ramp(months since launch) x base x cold_split_share`. The ramp is the mean launch curve of the 6 historical successor / predecessor pairs (`reports/eda/launch_curves.csv`, successor units divided by the predecessor's mean monthly demand in the 12 months before launch), averaged in the buckets months 1-3, 4-6, 7-12 and 13-24 as in 04. The three bases from 04 differ in how the predecessor level seen at 2026-10 is turned into a launch level: `base_plain` takes it as it is, `base_taper` divides it by the average predecessor ratio of the historical pairs in the same months relative to launch, and `base_family_norm` divides it by that ratio measured against the family trend. Leave-one-pair-out: each historical pair in turn is forecast with the ramp and the ratios of the other 5 pairs, using the same months relative to launch as each planned launch has at 2026-10 (for example 19 to 8 months before launch for `PMP-020`) and scored on its SKU total over the months that planned launch has in the test window. `oracle` uses the true pre-launch level and shows how much of the error comes from the ramp alone. The first two asserts check that the code reproduces the 04 ramp and ratios. The default `base_taper` is replaced only if another base is better by more than 0.01 WAPE, a larger margin than in section 6 because there are only 6 pairs. `COLD_BASE` in the run options overrides the choice.
""", r'''
lc = pd.read_csv("../reports/eda/launch_curves.csv")
cold_base = pd.read_csv(DATA + "cold_start_base.csv")
skm = pd.read_parquet(DATA + "sku_master_clean.parquet", columns=["SKU_ID", "Replaces_SKU", "Launch_Date", "EOL_Date", "Product_Family"])
hp = skm[skm["Replaces_SKU"].notna() & (skm["Launch_Date"] <= TEST_ORIGIN)]
PAIRS = {f"{r.Replaces_SKU}->{r.SKU_ID}": (r.Launch_Date, r.Product_Family) for r in hp.itertuples()}
assert len(PAIRS) == 6 and sorted(PAIRS) == sorted(lc["pair"].unique()), sorted(PAIRS)
lc["r"] = lc["predecessor_units"] / lc["predecessor_level"]
fam_m = cm.groupby(["Product_Family", "Date"], observed=True)["y"].sum()
BUCKETS = {"ramp_m1_3": (0, 3), "ramp_m4_6": (3, 6), "ramp_m7_12": (6, 12), "ramp_m13_24": (12, 24)}
END_DATE = fc["Date"].max()


def ramp_from(pairs):
    rm = lc[lc["pair"].isin(pairs) & lc["months_since_launch"].between(0, 23)].pivot(
        index="months_since_launch", columns="pair", values="normalised").mean(axis=1).reindex(range(24))
    out = np.empty(24)
    for a, b in BUCKETS.values():
        out[a:b] = rm.iloc[a:b].mean()
    return out


def pair_ratios(p, a, b):
    """Predecessor ratio (units / pre-launch level) in months a..b relative to launch, plain and relative to the family."""
    L, fam = PAIRS[p]
    s = fam_m.loc[fam]
    base = s[(s.index >= L - pd.DateOffset(months=12)) & (s.index < L)].mean()
    w = s[(s.index >= L + pd.DateOffset(months=a)) & (s.index <= L + pd.DateOffset(months=b))].mean()
    r = lc.loc[(lc["pair"] == p) & lc["months_since_launch"].between(a, b), "r"].mean()
    return r, r / (w / base)


RAMP = ramp_from(list(PAIRS))
assert np.allclose([RAMP[a] for a, _ in BUCKETS.values()], cold_base[list(BUCKETS)].iloc[0].to_numpy(), atol=1e-9), "ramp differs from 04"
rows = []
for c in cold_base.itertuples():
    a, b = [int(x) for x in c.origin_window_vs_launch.split(" to ")]
    rr_all = [pair_ratios(p, a, b) for p in PAIRS]
    assert abs(np.mean([x[0] for x in rr_all]) - c.hist_pred_ratio) < 1e-6, "predecessor ratio differs from 04"
    L = pd.Timestamp(c.launch + "-01")
    n_eval = min(24, (END_DATE.year - L.year) * 12 + END_DATE.month - L.month + 1)
    for p in PAIRS:
        others = [q for q in PAIRS if q != p]
        g = lc[lc["pair"] == p].set_index("months_since_launch")
        rr = [pair_ratios(q, a, b) for q in others]
        plain = g.loc[a:b, "predecessor_units"].mean()
        bases = {"base_plain": plain, "base_taper": plain / np.mean([x[0] for x in rr]),
                 "base_family_norm": plain / np.mean([x[1] for x in rr]), "oracle": g["predecessor_level"].iloc[0]}
        ramp_o = ramp_from(others)
        act_s = g.loc[0:n_eval - 1, "successor_units"].dropna()
        for k, v in bases.items():
            f_ = ramp_o[act_s.index.to_numpy()] * v
            rows.append({"launch": c.successor, "pair": p, "base": k, "months": len(act_s), "abs_err": np.abs(act_s.to_numpy() - f_).sum(),
                         "actual": act_s.sum(), "forecast": f_.sum()})
lopo = pd.DataFrame(rows)
COLD_LOPO = lopo.groupby("base")[["abs_err", "actual", "forecast"]].sum()
COLD_LOPO["WAPE"] = COLD_LOPO["abs_err"] / COLD_LOPO["actual"]
COLD_LOPO["bias"] = COLD_LOPO["forecast"] / COLD_LOPO["actual"] - 1
print("Leave-one-pair-out, pooled over the 6 pairs and the 3 launch windows (SKU totals):")
display(COLD_LOPO)
by_launch = lopo.groupby(["launch", "base"])[["abs_err", "actual"]].sum()
print("WAPE per launch window:")
display((by_launch["abs_err"] / by_launch["actual"]).unstack("base"))
COLD_MARGIN = 0.01
cand = COLD_LOPO.drop("oracle")["WAPE"]
best_b = cand.idxmin()
COLD_AUTO = best_b if cand[best_b] < cand["base_taper"] - COLD_MARGIN else "base_taper"
COLD_BASE_USED = COLD_BASE or COLD_AUTO
nh_bt = bt["SB_Class_24"] == "no_history"
print(f"Leave-one-pair-out choice: {COLD_AUTO} (best {best_b}, WAPE {cand[best_b]:.4f} vs base_taper {cand['base_taper']:.4f}) | "
      f"used: {COLD_BASE_USED}" + (" (set in the run options)" if COLD_BASE else ""))
print(f"For context, the GBM on the no_history rows of the 4 backtest folds (new series at their origin): {int(nh_bt.sum()):,} rows, "
      f"WAPE {wape(bt.loc[nh_bt, 'y'], bt.loc[nh_bt, 'f_final']):.4f}, bias {bias(bt.loc[nh_bt, 'y'], bt.loc[nh_bt, 'f_final']):+.4f} "
      "(series level, so not directly comparable with the SKU totals above)")
''')
concl("concl_cold")

code("adj_cold", """
Rule 2, part 2: apply the cold-start rule to the 10 new series with the chosen base. `months_since_launch` is 0 in the launch month, so month 0 to 2 use the months 1-3 ramp bucket, and so on; a month before launch would get 0 (the test grid starts at the launch month, so there is none). `cold_split_share` splits the SKU forecast over its regions and sums to 1 per SKU and month (assert). The table compares the GBM forecast of these rows with the rule per launch.
""", r'''
nh = (fc["SB_Class_24"] == "no_history").to_numpy()
cs = fc.loc[nh, SERIES].drop_duplicates()
assert len(cs) == 10 and cs["SKU_ID"].value_counts().to_dict() == {"PMP-020": 4, "PTC-029": 3, "THM-012": 3}, cs["SKU_ID"].value_counts()
assert nh.sum() == cold_base["test_rows"].sum() == 117, int(nh.sum())
cb = cold_base.set_index("successor")
msl = te["months_since_launch"].to_numpy(float)
share = te["cold_split_share"].to_numpy(float)
assert np.allclose(pd.Series(share[nh]).groupby([fc.loc[nh, "SKU_ID"].to_numpy(), fc.loc[nh, "Date"].to_numpy()]).sum(), 1.0)
base_row = fc["SKU_ID"].map(cb[COLD_BASE_USED]).to_numpy(float)
ramp_row = np.where(msl >= 0, RAMP[np.clip(np.nan_to_num(msl), 0, 23).astype(int)], 0.0)
f_cold = np.where(nh, ramp_row * base_row * share, np.nan)
cmp = fc[nh].assign(rule_forecast=f_cold[nh]).groupby("SKU_ID").agg(
    series=("Region", "nunique"), rows=("f", "size"), first_month=("Date", "min"), gbm_units=("f", "sum"), rule_units=("rule_forecast", "sum"))
cmp["base"] = cb.loc[cmp.index, COLD_BASE_USED]
display(cmp)
adjust("cold start ramp", nh, f_cold, f"ramp x {COLD_BASE_USED} x cold_split_share")
''')

code("pred_taper", """
Rule 3: predecessor run-out. Between a successor's launch and its own EOL, the predecessor (`pred_taper == 1`, 54 test rows of `PMP-003`, `PTC-005` and `THM-001`) should sell less as customers move to the successor. The GBM has seen this situation in training (`pred_taper` is a feature with historical examples), so it may already forecast the drop. The cell compares it with the simple rule `historical ratio x 12-month mean at the origin`, where the historical ratio is the mean predecessor units / pre-launch level from the launch month to the EOL over the 6 pairs in `launch_curves.csv`, on the run-out rows of the three backtest folds. The rule replaces the model only if it is better by more than 0.01 WAPE (the same small-sample margin as the cold-start base; the ratio is taken over all 6 pairs, so the comparison slightly favours the rule). `PRED_TAPER_FACTOR` in the run options forces a factor. The test table shows the model's implied ratio on the 54 rows. The hand-over tables then show the monthly SKU totals of each predecessor and successor and their sum from 3 months before the launch to 3 months after the EOL, so you can see whether the family total stays smooth through the hand-over.
""", r'''
tp = (te["pred_taper"] == 1).to_numpy()
assert tp.sum() == 54, int(tp.sum())
rm12 = te["roll_mean_12"].fillna(0).to_numpy(float)
hist_taper = lc[(lc["months_since_launch"] >= 0) & lc["predecessor_units"].notna()].groupby("pair")["r"].mean()
TAPER_HIST = float(hist_taper.mean())
print("Historical predecessor units / pre-launch level from the launch month to the EOL:", hist_taper.round(3).to_dict(),
      f"| mean {TAPER_HIST:.3f}")
tp_bt = (tr.loc[bt.index, "pred_taper"] == 1).to_numpy() & bt["fold"].isin(BT_LABELS).to_numpy()
d_tp = bt[tp_bt].assign(f_rule=lambda d: TAPER_HIST * d["roll_mean_12"].fillna(0))
w_model, w_rule = wape(d_tp["y"], d_tp["f_final"]), wape(d_tp["y"], d_tp["f_rule"])
print(f"Backtest folds, predecessor run-out rows: {len(d_tp)} rows, {d_tp['y'].sum():,.0f} units | WAPE model {w_model:.4f} "
      f"(bias {bias(d_tp['y'], d_tp['f_final']):+.4f}, implied ratio {d_tp['f_final'].sum() / d_tp['roll_mean_12'].sum():.3f}) vs "
      f"{TAPER_HIST:.3f} x 12-month mean {w_rule:.4f} (bias {bias(d_tp['y'], d_tp['f_rule']):+.4f})")
TAPER_AUTO = TAPER_HIST if w_rule < w_model - COLD_MARGIN else None
TAPER_USED = PRED_TAPER_FACTOR if PRED_TAPER_FACTOR is not None else TAPER_AUTO
imp_lvl = fc[tp].assign(rm12=rm12[tp]).groupby("SKU_ID").agg(rows=("f", "size"), model_units=("f", "sum"), mean12_units=("rm12", "sum"))
imp_lvl["implied_ratio"] = imp_lvl["model_units"] / imp_lvl["mean12_units"]
print("Test rows: model forecast vs the 12-month mean at 2026-10")
display(imp_lvl)
if TAPER_USED is not None:
    adjust("predecessor taper", tp, TAPER_USED * rm12,
           f"{TAPER_USED:.3f} x roll_mean_12 ({'run options' if PRED_TAPER_FACTOR is not None else 'backtest choice'})")
else:
    print("The model forecast is kept on the predecessor rows (the historical ratio does not beat it by more than 0.01 WAPE).")
for c in cold_base.itertuples():
    L, E = pd.Timestamp(c.launch + "-01"), pd.Timestamp(c.pred_EOL + "-01")
    win = pd.date_range(L - pd.DateOffset(months=3), min(E + pd.DateOffset(months=3), END_DATE), freq="MS")
    hand = pd.DataFrame({role: fc[(fc["SKU_ID"] == s) & fc["Date"].isin(win)].groupby("Date")["f"].sum().reindex(win, fill_value=0.0)
                         for role, s in [(f"predecessor {c.predecessor}", c.predecessor), (f"successor {c.successor}", c.successor)]}).T
    hand.loc["total"] = hand.sum()
    hand.columns = [f"{d:%Y-%m}" for d in hand.columns]
    print(f"{c.predecessor} -> {c.successor}: launch {c.launch}, predecessor EOL {c.pred_EOL}, predecessor level at 2026-10 "
          f"{c.base_plain:.0f} units per month")
    display(hand.round(0))
''')

code("adj_orion", """
Rule 4: Orion Driveline North America plans a retooling shutdown in 2027-07 and 2027-08 (event EV-062, `orion_na_shutdown == 1` on 124 test rows). The flag is never 1 in training, so the model cannot have learned it. The closest analogue in the history is the labour strike at Nexon Motor Group's European plants in 2023-10 and 2023-11 (EV-038, flag `nexon_strike`): also a customer-level stop of about two months. The backtest folds whose model was trained before the strike (training rows never have `nexon_strike = 1`) give its effect: the ratio actual / forecast on the strike rows divided by the same ratio on the other rows of the same series and fold, so a general bias of the model on these series cancels out. The calibrated factor is clipped to 0 to 1 and used unless `ORION_FACTOR` is set in the run options. The ratio in the two months after the strike is printed to show whether there was a catch-up; it is not applied. The regional North America July retooling weeks (`na_retooling`) are a separate, yearly event that the model already knows from history.
""", r'''
orion = (te["orion_na_shutdown"] == 1).to_numpy()
assert orion.sum() == 124 and int((tr["orion_na_shutdown"] == 1).sum()) == 0
assert set(fc.loc[orion, "Customer_Name"]) == {"Orion Driveline"} and set(fc.loc[orion, "Region"]) == {"North America"}
strike = tr.loc[bt.index, "nexon_strike"].to_numpy() == 1
s_keys = bt.loc[strike, SERIES].astype(str).drop_duplicates()
in_s = bt[SERIES].astype(str).merge(s_keys.assign(_s=1), on=SERIES, how="left")["_s"].notna().to_numpy()
last_m = bt.loc[strike, "Date"].max()
post = bt["Date"].isin([last_m + pd.DateOffset(months=k) for k in (1, 2)]).to_numpy() & in_s
cal_folds = [LAB[B] for B in FOLDS if strike[(bt["fold"] == LAB[B]).to_numpy()].any() and not (tr.loc[train_mask(B), "nexon_strike"] == 1).any()]
rows = []
for fl in cal_folds:
    f_ = (bt["fold"] == fl).to_numpy()
    for part, mk in [("strike months", f_ & strike), ("2 months after", f_ & post), ("other months", f_ & in_s & ~strike & ~post)]:
        rows.append({"fold": fl, "rows": part, "n": int(mk.sum()), "actual": bt.loc[mk, "y"].sum(), "forecast": bt.loc[mk, "f_final"].sum()})
orion_cal = pd.DataFrame(rows)
orion_cal["actual_over_forecast"] = orion_cal["actual"] / orion_cal["forecast"]
display(orion_cal.set_index(["fold", "rows"]))
ORION_FALLBACK = 0.5
if cal_folds:
    g = orion_cal.groupby("rows")[["actual", "forecast"]].sum()
    ratio = g["actual"] / g["forecast"]
    ORION_CAL = float(np.clip(ratio["strike months"] / ratio["other months"], 0, 1))
    print(f"Calibrated on folds {cal_folds}: strike months {ratio['strike months']:.3f}, other months {ratio['other months']:.3f}, "
          f"2 months after {ratio['2 months after']:.3f} (relative {ratio['2 months after'] / ratio['other months']:.3f}) | factor {ORION_CAL:.3f}")
else:
    ORION_CAL = ORION_FALLBACK
    print(f"No fold was trained before the strike: using the documented fallback factor {ORION_FALLBACK}")
ORION_FACTOR_USED = float(ORION_FACTOR) if ORION_FACTOR is not None else ORION_CAL
fc["f_pre_orion"] = fc["f"].copy()
o_months = fc[(fc["Customer_Name"] == "Orion Driveline") & (fc["Region"] == "North America") &
              fc["Date"].between("2027-05-01", "2027-10-01")].groupby("Date")["f"].sum().rename("before")
adjust("Orion NA shutdown", orion, fc["f"].to_numpy() * ORION_FACTOR_USED,
       f"x {ORION_FACTOR_USED:.3f} ({'run options' if ORION_FACTOR is not None else 'Nexon strike calibration'})")
o_months = pd.concat([o_months, fc[(fc["Customer_Name"] == "Orion Driveline") & (fc["Region"] == "North America") &
                                   fc["Date"].between("2027-05-01", "2027-10-01")].groupby("Date")["f"].sum().rename("after")], axis=1)
print("Orion Driveline North America, monthly forecast 2027-05 to 2027-10:")
display(o_months.rename(lambda d: f"{d:%Y-%m}"))
''')
concl("concl_orion")

code("adj_dormant", """
Rule 5: dormant series (`dormant == 1`: no order in the 6 months before 2026-10; 16 test series, 304 rows) get a zero forecast if experiment (f) kept the zero rule (`ZERO_RULE['dormant']`), otherwise the model forecast stays. The same is done for `too_few_orders` if (f) kept that rule, but no test series is in that class.
""", r'''
dm_te = (te["dormant"] == 1).to_numpy()
assert dm_te.sum() == 304 and fc.loc[dm_te, SERIES].drop_duplicates().shape[0] == 16, int(dm_te.sum())
print("Dormant test series by family:", fc[dm_te].drop_duplicates(SERIES)["Product_Family"].value_counts().to_dict())
if ZERO_RULE["dormant"]:
    adjust("dormant zero", dm_te, 0.0, "ZERO_RULE['dormant'] from experiment (f)")
else:
    print(f"ZERO_RULE['dormant'] is False: model forecast kept ({fc.loc[dm_te, 'f'].sum():,.1f} units)")
tfo_te = (fc["SB_Class_24"] == "too_few_orders").to_numpy()
print(f"too_few_orders test rows: {int(tfo_te.sum())}")
if ZERO_RULE["too_few_orders"] and tfo_te.any():
    adjust("too_few_orders zero", tfo_te, 0.0, "ZERO_RULE['too_few_orders'] from experiment (f)")
''')

code("adj_backorders", """
Rule 6, a check rather than a change: back-orders. In 2026-10, 16 series had back-ordered units (178 units in `inventory_stockouts.csv`). These units will be shipped in 2026-11, but they are demand of 2026-10, which the unconstrained target already counts there (problem.md section 8.2), so adding them to the 2026-11 forecast would count them twice. The table shows the 2026-11 forecast of these series next to their 12-month mean and their 2026-10 demand (`lag_0`); nothing is added. The second print lists the price changes in the window: +4.5% in 2027-01 and +4.0% in 2028-01 enter through `price_change_pct`, and no large increase is announced (`price_announce_large` and `prebuy` are 0), so no pre-buy bump is added before them.
""", r'''
so = pd.read_csv(RAW + "inventory_stockouts.csv", usecols=["Date", "SKU_ID", "Region", "Backordered_Units"])
bo = so[(so["Date"] == "2026-10") & (so["Backordered_Units"] > 0)]
assert len(bo) == 16 and int(bo["Backordered_Units"].sum()) == 178, (len(bo), bo["Backordered_Units"].sum())
nov = fc[fc["Date"] == "2026-11-01"].assign(roll_mean_12=te["roll_mean_12"], lag_0=te["lag_0"])
bo_tab = bo.merge(nov[SERIES + ["roll_mean_12", "lag_0", "f_model", "f"]], on=SERIES, how="left")
display(bo_tab.set_index(SERIES))
in_test = bo_tab["f"].notna()
print(f"Back-ordered series in the test grid: {int(in_test.sum())} of {len(bo)}; their 2026-11 forecast {bo_tab['f'].sum():,.1f} units "
      f"vs 12-month mean {bo_tab.loc[in_test, 'roll_mean_12'].sum():,.1f}; back-orders not added: {int(bo['Backordered_Units'].sum())} units")
ADJUSTMENTS.append({"rule": "back-orders (none added)", "rows": int(in_test.sum()), "series": int(in_test.sum()),
                    "units_before": float(bo_tab["f"].sum()), "units_after": float(bo_tab["f"].sum()), "change": 0.0,
                    "note": "2026-10 back-orders are 2026-10 demand"})
pcp = te.groupby("Date")["price_change_pct"].first()
print("Price change months in the window:", {f"{d:%Y-%m}": float(v) for d, v in pcp[pcp != 0].items()},
      f"| price_announce_large rows {int((te['price_announce_large'] != 0).sum())}, prebuy rows {int((te['prebuy'] != 0).sum())}")
adj_tab = pd.DataFrame(ADJUSTMENTS)
display(adj_tab)
print(f"Forecast total: model {fc['f_model'].sum():,.0f} units -> after the rules {fc['f'].sum():,.0f} units")
''')

# ---------------------------------------------------------------------------
code("quantiles", """
P10, P50 and P90 (the levels in `QUANTILE_LEVELS`). P50 is the adjusted point forecast `f`. The interval comes from the backtest errors: on the folds in `QUANTILE_FIT` (by default the three backtest folds), the ratio actual / forecast of `f_final` is computed per row and its 10% and 90% quantiles are taken in groups of horizon bucket (1-3, 4-6, 7-12, 13-19) x forecast size (`QUANTILE_BINS` bins with equal row counts, so small forecasts, which are relatively more uncertain, get their own wider ratios). A test row's interval is its P50 times the ratios of its group, and a row set to 0 (EOL, dormant) gets 0, 0, 0. These ratios describe the GBM's errors, so they are too narrow for rows whose P50 comes from a rule, and those rows are widened with the errors of the rule itself. **Cold start:** the leave-one-pair-out SKU totals of the used base (actual / forecast, section 10) give a level ratio at each level; it is combined with the row ratio in log space (`exp(sqrt(log(r_row)^2 + log(r_level)^2))`, the usual sum for two independent errors), because the pair totals do not include the row-to-row noise. **Predecessor run-out:** the ratios of the method used on these rows (the model, or the taper rule) on the backtest run-out rows; the band takes the wider of these and the GBM ratios. **Orion shutdown:** the upper bound allows for no shutdown effect at all, so P90 is at least the forecast before the factor times its upper ratio. The table compares the band sums of these rows before and after widening. The widened bands rest on few cases (18 pair totals for the cold start, about a hundred run-out rows) and cannot be checked on the holdout, which only scores model rows. P10 is capped at P50 and P90 floored at P50. The holdout fold checks the calibration: with the default the holdout is not used to build the ratios, so the share of actuals below P10 should be near 10% and below P90 near 90%. Pinball loss is shown scaled by the actual units (lower is better). Finally the three columns are rounded to whole units with the same plain rounding as the submission (rounding keeps the order) and written to `forecast_quantiles.csv` in the run folder (`QUANTILES_PATH`; section 15 copies it to `outputs/forecast_quantiles.csv` when `PUBLISH` is True).
""", r'''
lo, _, hi = QUANTILE_LEVELS
fit_labels = BT_LABELS if QUANTILE_FIT == "backtest" else BT_LABELS + [HO_LABEL]
qf = bt.loc[bt["fold"].isin(fit_labels) & (bt["f_final"] > 0), ["y", "f_final", "h_bucket"]].copy()
_, EDGES = pd.qcut(qf["f_final"], QUANTILE_BINS, retbins=True, duplicates="drop")
EDGES[0], EDGES[-1] = -np.inf, np.inf
qf["ratio"] = qf["y"] / qf["f_final"]
qf["sbin"] = pd.cut(qf["f_final"], EDGES, labels=False)
QR = qf.groupby([qf["h_bucket"].astype(str), "sbin"])["ratio"].quantile([lo, hi]).unstack()
QR.columns = ["r_lo", "r_hi"]
QR["rows"] = qf.groupby([qf["h_bucket"].astype(str), "sbin"]).size()
H_LABELS = ["1-3", "4-6", "7-12", "13-19"]


def row_ratios(f, h_bucket):
    """Lower and upper ratio of each row's group (horizon bucket x forecast-size bin); 1 where the group is unknown."""
    f = np.asarray(f, float)
    key = pd.MultiIndex.from_arrays([np.asarray(h_bucket).astype(str), pd.cut(f, EDGES, labels=False)])
    r = QR[["r_lo", "r_hi"]].reindex(key).to_numpy()
    r = np.where(np.isnan(r), 1.0, r)
    return r[:, 0].copy(), r[:, 1].copy()


def intervals(f, h_bucket):
    f = np.asarray(f, float)
    r_lo, r_hi = row_ratios(f, h_bucket)
    return np.minimum(f * r_lo, f), f, np.maximum(f * r_hi, f)


def pinball(y, p, q):
    d = np.asarray(y, float) - np.asarray(p, float)
    return np.maximum(q * d, (q - 1) * d).sum() / np.asarray(y, float).sum()


print(f"Ratios from folds {fit_labels}, {len(qf):,} rows; forecast-size bin edges {np.round(EDGES[1:-1], 1).tolist()}")
display(QR)
ho_d = bt[bt["fold"] == HO_LABEL]
p_lo, p_mid, p_hi = intervals(ho_d["f_final"], ho_d["h_bucket"])
cal_rows = []
for grp, mk in [("all", np.ones(len(ho_d), bool))] + [(h, (ho_d["h_bucket"].astype(str) == h).to_numpy()) for h in H_LABELS]:
    y_ = ho_d["y"].to_numpy(float)[mk]
    cal_rows.append({"h_bucket": grp, "rows": int(mk.sum()), f"share_below_{QCOLS[0]}": (y_ < p_lo[mk]).mean(),
                     f"share_below_{QCOLS[2]}": (y_ < p_hi[mk]).mean(), f"pinball_{QCOLS[0]}": pinball(y_, p_lo[mk], lo),
                     f"pinball_{QCOLS[1]}": pinball(y_, p_mid[mk], 0.5), f"pinball_{QCOLS[2]}": pinball(y_, p_hi[mk], hi)})
QCAL = pd.DataFrame(cal_rows).set_index("h_bucket")
print(f"Calibration on the holdout fold {HO_LABEL} (targets {lo:.0%} and {hi:.0%})"
      + (" | warning: QUANTILE_FIT is 'all', so the holdout is inside the fit and this check is optimistic" if QUANTILE_FIT == "all" else ""))
display(QCAL)
fc["h_bucket"] = pd.cut(fc["h"], [0, 3, 6, 12, 19], labels=H_LABELS).astype(str)
f_te = fc["f"].to_numpy(float)
r_lo, r_hi = row_ratios(f_te, fc["h_bucket"])
gbm_lo, gbm_hi = np.minimum(f_te * r_lo, f_te), np.maximum(f_te * r_hi, f_te)
zero_rows = fc["rule"].isin(["EOL zero", "dormant zero", "too_few_orders zero"]).to_numpy()
QWIDEN = {}
# cold start: SKU-total errors of the used base in leave-one-pair-out, added to the row ratios in log space
lp = lopo[(lopo["base"] == COLD_BASE_USED) & (lopo["forecast"] > 0)]
c_ratio = (lp["actual"] / lp["forecast"]).to_numpy(float)
c_lo, c_hi = min(float(np.quantile(c_ratio, lo)), 1.0), max(float(np.quantile(c_ratio, hi)), 1.0)
with np.errstate(divide="ignore", invalid="ignore"):
    r_lo[nh] = np.exp(-np.sqrt(np.log(np.minimum(r_lo[nh], 1.0)) ** 2 + np.log(c_lo) ** 2))
    r_hi[nh] = np.exp(np.sqrt(np.log(np.maximum(r_hi[nh], 1.0)) ** 2 + np.log(c_hi) ** 2))
QWIDEN["cold start"] = {"source": f"leave-one-pair-out {COLD_BASE_USED}, {len(c_ratio)} SKU totals", "r_lo": c_lo, "r_hi": c_hi}
# predecessor run-out: row errors of the method used on these rows (model or taper rule) on the backtest run-out rows
f_tp_bt = (TAPER_USED * d_tp["roll_mean_12"].fillna(0)).to_numpy(float) if TAPER_USED is not None else d_tp["f_final"].to_numpy(float)
ok = f_tp_bt > 0
t_ratio = d_tp["y"].to_numpy(float)[ok] / f_tp_bt[ok]
if len(t_ratio):
    t_lo, t_hi = float(np.quantile(t_ratio, lo)), float(np.quantile(t_ratio, hi))
    r_lo[tp], r_hi[tp] = np.minimum(r_lo[tp], t_lo), np.maximum(r_hi[tp], t_hi)
    QWIDEN["predecessor taper"] = {"source": f"{'taper rule' if TAPER_USED is not None else 'model'} on {len(t_ratio)} backtest run-out rows",
                                   "r_lo": t_lo, "r_hi": t_hi}
q_lo, q_mid, q_hi = np.minimum(f_te * r_lo, f_te), f_te, np.maximum(f_te * r_hi, f_te)
# Orion: the upper bound allows for no shutdown effect at all (the forecast before the factor, with its own upper ratio)
ow = orion & ~zero_rows
pre = fc["f_pre_orion"].to_numpy(float)
_, pre_hi = row_ratios(pre[ow], fc.loc[ow, "h_bucket"])
q_hi[ow] = np.maximum(q_hi[ow], pre[ow] * np.maximum(pre_hi, r_hi[ow]))
QWIDEN["Orion NA shutdown"] = {"source": f"upper bound = forecast before the x {ORION_FACTOR_USED:.3f} factor x its upper ratio",
                               "r_lo": None, "r_hi": None}
wide_rows = []
for grp, mk in [("model rows", (fc["rule"] == "model").to_numpy()), ("cold start", nh), ("predecessor taper", tp), ("Orion NA shutdown", ow)]:
    wide_rows.append({"rows": grp, "n": int(mk.sum()), "P50": q_mid[mk].sum(), f"{QCOLS[0]}_gbm_band": gbm_lo[mk].sum(),
                      f"{QCOLS[2]}_gbm_band": gbm_hi[mk].sum(), QCOLS[0]: q_lo[mk].sum(), QCOLS[2]: q_hi[mk].sum()})
print("Bands of the rule rows, before (GBM ratios only) and after widening, unrounded sums:")
display(pd.DataFrame(wide_rows).set_index("rows"))
print("Widening used:", {k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in QWIDEN.items()})
fc[QCOLS[0] + "_raw"], fc[QCOLS[2] + "_raw"] = q_lo, q_hi
assert (q_lo <= q_mid + 1e-9).all() and (q_mid <= q_hi + 1e-9).all() and (q_lo >= 0).all()
fc["units"] = np.round(fc["f"]).astype(np.int64)
fc[QCOLS[0]], fc[QCOLS[1]], fc[QCOLS[2]] = np.round(q_lo).astype(np.int64), fc["units"], np.round(q_hi).astype(np.int64)
assert (fc[QCOLS[0]] <= fc[QCOLS[1]]).all() and (fc[QCOLS[1]] <= fc[QCOLS[2]]).all() and (fc[QCOLS[0]] >= 0).all()
zero_rows = fc["rule"].isin(["EOL zero", "dormant zero", "too_few_orders zero"])
assert (fc.loc[zero_rows, QCOLS] == 0).all().all()
qout = fc[["Date", "SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel"] + QCOLS].copy()
qout["Date"] = qout["Date"].dt.strftime("%Y-%m")
qout.to_csv(QUANTILES_PATH, index=False, lineterminator="\n")
print(f"Wrote {QUANTILES_PATH}: {len(qout):,} rows | totals {QCOLS[0]} {qout[QCOLS[0]].sum():,}, {QCOLS[1]} {qout[QCOLS[1]].sum():,}, "
      f"{QCOLS[2]} {qout[QCOLS[2]].sum():,} | rows with {QCOLS[0]} = {QCOLS[2]}: {int((qout[QCOLS[0]] == qout[QCOLS[2]]).sum()):,}")
''', heading="## 11. P10 / P50 / P90")

# ---------------------------------------------------------------------------
code("hierarchy", """
The forecast rows are SKU x Region, and every higher level (family, region, family x region, month, total) is the sum of the rows, so the totals are consistent by construction (bottom-up). The submission needs whole units, and experiment (i) chose plain rounding of each row. The first table shows what rounding does to the total and to each family. The next two tables put the forecast for 2027 (the only complete calendar year in the window) next to the actual demand of 2024 and 2025 per family and per region, with the change against 2025, as a sanity check of the level. The last part checks the written file rather than `fc` itself: the quantile file is read back from disk, its `P50` totals per family, region and month are computed with the family taken from `sku_master_clean` by `SKU_ID` (not from the `Product_Family` column of `fc`), and they must equal the totals of `fc`. This catches a file that was written from the wrong rows, a lost or duplicated row and a wrong family label; that the higher levels are sums of the rows is true by construction and is not tested.
""", r'''
rnd = fc.groupby("Product_Family")[["f", "units"]].sum()
rnd.loc["total"] = rnd.sum()
rnd["rounding_change"] = rnd["units"] - rnd["f"]
rnd["change_pct"] = rnd["rounding_change"] / rnd["f"] * 100
display(rnd)
print(f"Rows rounded to 0: {int(((fc['f'] > 0) & (fc['units'] == 0)).sum()):,}; rows with a 0 forecast: {int((fc['units'] == 0).sum()):,} "
      f"of {len(fc):,}")
cm_y = cm.assign(year=cm["Date"].dt.year)
fc_y = fc.assign(year=fc["Date"].dt.year)
for lvl in ["Product_Family", "Region"]:
    a = cm_y[cm_y["year"].isin([2024, 2025])].pivot_table(index=lvl, columns="year", values="y", aggfunc="sum", observed=True)
    a.columns = [f"actual_{c}" for c in a.columns]
    a.index = a.index.astype(str)
    a["forecast_2027"] = fc_y[fc_y["year"] == 2027].groupby(lvl)["units"].sum()
    a.loc["total"] = a.sum()
    a["change_2027_vs_2025_pct"] = (a["forecast_2027"] / a["actual_2025"] - 1) * 100
    display(a)
fam_tot = fc.groupby("Product_Family")["units"].sum()
reg_tot = fc.groupby("Region")["units"].sum()
month_tot = fc.groupby(fc["Date"].dt.strftime("%Y-%m"))["units"].sum()
total = int(fc["units"].sum())
qback = pd.read_csv(QUANTILES_PATH)
fam_of = skm.drop_duplicates("SKU_ID").set_index("SKU_ID")["Product_Family"].astype(str)
assert len(qback) == len(fc) and qback["SKU_ID"].isin(fam_of.index).all() and not qback.duplicated(["Date", "SKU_ID", "Region"]).any()
f_fam = qback.groupby(qback["SKU_ID"].map(fam_of))[QCOLS[1]].sum()
f_reg = qback.groupby("Region")[QCOLS[1]].sum()
f_month = qback.groupby("Date")[QCOLS[1]].sum()
same = lambda a, b: list(a.sort_index().index) == list(b.sort_index().index) and (a.sort_index().to_numpy() == b.sort_index().to_numpy()).all()
assert int(qback[QCOLS[1]].sum()) == total, "file total differs from the forecast"
assert same(f_fam, fam_tot), "family totals in the file differ (family from sku_master_clean)"
assert same(f_reg, reg_tot), "region totals in the file differ"
assert same(f_month, month_tot), "monthly totals in the file differ"
print(f"File checks passed: {QUANTILES_PATH} read back, {len(qback):,} rows, no duplicate keys; its {QCOLS[1]} totals per family "
      f"(from sku_master_clean), region ({len(f_reg)}) and month ({len(f_month)}) equal the forecast, total {total:,} units")
''', heading="## 12. Hierarchy and integer forecasts")

# ---------------------------------------------------------------------------
code("submission", """
Build the submission file `submission.csv` in the run folder (`SUBMISSION_PATH`; section 15 copies it to `outputs/submission.csv` when `PUBLISH` is True) with the columns of `student_data/sample_submission.csv` (`Date`, `SKU_ID`, `Region`, `Units_Sold_Forecast`; `Date` as a `YYYY-MM` string) in exactly the row order of `student_data/test.csv`. The forecast is merged onto the test keys one to one, and the asserts check the number of rows, the order, that there are no missing values, that every value is a non-negative integer, that the 156 after-EOL rows are 0 and that `Units_Sold_Forecast` equals P50 in the quantile file. The file is read back and checked again.
""", r'''
test_keys = pd.read_csv(RAW + "test.csv", usecols=["Date", "SKU_ID", "Region"])
sample = pd.read_csv(RAW + "sample_submission.csv")
src_ = fc[["Date", "SKU_ID", "Region", "units"]].assign(Date=fc["Date"].dt.strftime("%Y-%m"), Region=fc["Region"].astype(str),
                                                        after_eol=te["after_eol"].to_numpy())
sub = test_keys.merge(src_, on=["Date", "SKU_ID", "Region"], how="left", validate="one_to_one")
assert len(sub) == len(test_keys) == 58_219 and sub["units"].notna().all()
assert (sub[["Date", "SKU_ID", "Region"]].to_numpy() == test_keys.to_numpy()).all(), "row order differs from test.csv"
assert (sub["after_eol"] == 1).sum() == 156 and (sub.loc[sub["after_eol"] == 1, "units"] == 0).all()
sub = sub.rename(columns={"units": "Units_Sold_Forecast"})[list(sample.columns)]
sub["Units_Sold_Forecast"] = sub["Units_Sold_Forecast"].astype(np.int64)
assert list(sub.columns) == ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"] and (sub["Units_Sold_Forecast"] >= 0).all()
assert sample["Date"].str.fullmatch(r"\d{4}-\d{2}").all() and sub["Date"].str.fullmatch(r"\d{4}-\d{2}").all()
sub.to_csv(SUBMISSION_PATH, index=False, lineterminator="\n")
chk = pd.read_csv(SUBMISSION_PATH)
qchk = pd.read_csv(QUANTILES_PATH)
assert chk.shape == (58_219, 4) and (chk[["Date", "SKU_ID", "Region"]].to_numpy() == test_keys.to_numpy()).all()
assert chk["Units_Sold_Forecast"].dtype.kind == "i" and chk["Units_Sold_Forecast"].min() >= 0
assert (qchk[["Date", "SKU_ID", "Region"]].to_numpy() == test_keys.to_numpy()).all() and (qchk[QCOLS[1]] == chk["Units_Sold_Forecast"]).all()
print(f"Wrote {SUBMISSION_PATH}: {len(chk):,} rows, columns {list(chk.columns)}, total {chk['Units_Sold_Forecast'].sum():,} units, "
      f"zeros {int((chk['Units_Sold_Forecast'] == 0).sum()):,}, max {chk['Units_Sold_Forecast'].max():,}")
print(chk.head())
''', heading="## 13. Submission")

code("forecast_charts", """
Two charts of the result. The first shows the monthly total demand from 2019-01 to 2026-10 (`clean_monthly`) and the forecast from 2026-11 to 2028-05 with the P10 to P90 band. The band is the sum of the row quantiles, which is wider than a real 80% band of the total, because the row errors partly cancel when they are added up. The second shows the same per family, so a family whose level jumps or drops at the origin stands out.
""", r'''
hist_m = cm.groupby("Date")["y"].sum()
fq = fc.groupby("Date")[[QCOLS[0], QCOLS[1], QCOLS[2]]].sum()
fig, ax = plt.subplots(figsize=(13, 4.5))
ax.plot(hist_m.index, hist_m.values, color="black", lw=1.5, label="actual demand")
ax.plot(fq.index, fq[QCOLS[1]], color="tab:blue", lw=2, label=f"forecast {QCOLS[1]}")
ax.fill_between(fq.index, fq[QCOLS[0]], fq[QCOLS[2]], color="tab:blue", alpha=0.2, label=f"{QCOLS[0]} to {QCOLS[2]} (sum of rows)")
ax.axvline(TEST_ORIGIN, color="grey", ls="--", lw=0.8)
ax.set_ylabel("Units per month")
ax.set_title("Total monthly demand: history and forecast")
ax.legend()
plt.show()
fams = sorted(fc["Product_Family"].unique())
fig, axes = plt.subplots(2, 4, figsize=(16, 6.5), sharex=True)
hist_f = cm.groupby(["Product_Family", "Date"], observed=True)["y"].sum()
fq_f = fc.groupby(["Product_Family", "Date"])[[QCOLS[0], QCOLS[1], QCOLS[2]]].sum()
for ax, fam in zip(axes.ravel(), fams):
    h_ = hist_f.loc[fam]
    q_ = fq_f.loc[fam]
    ax.plot(h_.index, h_.values, color="black", lw=1)
    ax.plot(q_.index, q_[QCOLS[1]], color="tab:blue", lw=1.5)
    ax.fill_between(q_.index, q_[QCOLS[0]], q_[QCOLS[2]], color="tab:blue", alpha=0.2)
    ax.set_title(fam, fontsize=10)
    ax.tick_params(axis="x", labelrotation=45, labelsize=8)
for ax in axes.ravel()[len(fams):]:
    ax.axis("off")
fig.suptitle("Monthly demand per family: history (black) and forecast with band (blue)")
plt.tight_layout()
plt.show()
print(f"Last 12 months of history (2025-11 to 2026-10): {hist_m.loc['2025-11-01':].sum():,.0f} units | first 12 forecast months "
      f"(2026-11 to 2027-10): {fq.loc[:'2027-10-01', QCOLS[1]].sum():,.0f} units")
''')

# ---------------------------------------------------------------------------
code("final_summary", """
Print the settings and the key numbers of this run from the variables, so the summary always matches what was executed: the GBM configuration (without the feature list), the class methods and zero rules, the cold-start base and Orion factor that were used, the adjustments table, the quantile calibration on the holdout, the forecast totals per year, the output files with their row counts, the total runtime and the peak memory of the kernel.
""", r'''
import resource

print("GBM_CONFIG:", {k: v for k, v in GBM_CONFIG.items() if k != "features"})
print(f"Features: {len(GBM_CONFIG['features'])} | final fit: {FINAL_FIT}")
print("RUN_EXPERIMENTS:", RUN_EXPERIMENTS, "| EXTRA_PARAMS:", EXTRA_PARAMS)
print("CLASS_METHOD:", CLASS_METHOD, "| ZERO_RULE:", ZERO_RULE)
print(f"Cold-start base: {COLD_BASE_USED} | Orion factor: {ORION_FACTOR_USED:.3f} | predecessor taper factor: {TAPER_USED}")
print("Quantile widening of the rule rows:", {k: v["source"] for k, v in QWIDEN.items()})
bt_sum = fold_table(bt, ["f_snaive", "f_final_round"])
print("Backtest WAPE of this run (rounded final candidate vs seasonal naive):")
display(bt_sum)
print("Adjustments:")
display(pd.DataFrame(ADJUSTMENTS))
print(f"Quantile calibration on the holdout ({QUANTILE_FIT} fit):")
display(QCAL.loc[["all"]])
print("Forecast per calendar year:")
display(fc.assign(year=fc["Date"].dt.year).groupby("year")[QCOLS].sum())
print(f"Run {RUN_ID}, files in {RUN_DIR}:")
for path in [SUBMISSION_PATH, QUANTILES_PATH] + [RUN_DIR + n for n in ["backtest_metrics.csv", "experiments.csv", "gbm_fits.csv"]]:
    print(f"{path}: {len(pd.read_csv(path)):,} rows, {os.path.getsize(path) / 1e6:.2f} MB")
print(f"LightGBM fits in this run: {len(FIT_LOG)} ({sum(f['seconds'] for f in FIT_LOG):.0f}s)")
print(f"Total runtime: {(time.time() - T_START) / 60:.1f} minutes | peak memory of the kernel: "
      f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:,.0f} MB")
''', heading="## 14. Final summary")

# ---------------------------------------------------------------------------
code("save_run", """
Close the run. `gbm_fits.csv` in the run folder is rewritten with the final fit added. `settings.json` is rewritten with the run options, the choices the notebook made (the effective LightGBM parameters including `EXTRA_PARAMS`, rounds, features, class methods, zero rules, cold-start base, Orion and taper factors, quantile widening) and the key numbers. One line per run goes into `outputs/runs/run_log.csv`; a line with the same `RUN_ID` is replaced, so re-running a tag does not duplicate it. With `PUBLISH = True` the six output files are then copied to the default paths (`outputs/`, `reports/modeling/`, `data/processed/`), which happens only here, so a run that stops early never leaves a half-updated set of default files. The table lists every run in the log with the best pooled backtest WAPE first, so you can compare iterations; `WAPE_backtest` and `WAPE_holdout` are the rounded final candidate, `snaive_backtest` is the seasonal naive bar.
""", r'''
pd.DataFrame(FIT_LOG).to_csv(RUN_DIR + "gbm_fits.csv", index=False, lineterminator="\n")
wt, bs = fold_table(bt, ["f_final_round", "f_snaive"]), fold_table(bt, ["f_final_round"], "bias")
RUN_METRICS = {"WAPE_backtest": float(wt.loc["f_final_round", "pooled_backtest"]), "WAPE_holdout": float(wt.loc["f_final_round", HO_LABEL]),
               "bias_backtest": float(bs.loc["f_final_round", "pooled_backtest"]), "bias_holdout": float(bs.loc["f_final_round", HO_LABEL]),
               "snaive_backtest": float(wt.loc["f_snaive", "pooled_backtest"]),
               f"holdout_below_{QCOLS[0]}": float(QCAL.loc["all", f"share_below_{QCOLS[0]}"]),
               f"holdout_below_{QCOLS[2]}": float(QCAL.loc["all", f"share_below_{QCOLS[2]}"]),
               **{f"units_{c}": int(fc[c].sum()) for c in QCOLS}, "lgb_fits": len(FIT_LOG),
               "minutes": round((time.time() - T_START) / 60, 1)}
CHOSEN = {"objective": OBJ, "lgb_params": GBM_CONFIG["params"], "rounds": ROUNDS, "final_rounds": R_FINAL,
          "features": GBM_CONFIG["features"], "uplift": UPLIFT, "trend_chassis_ice": TREND, "class_method": CLASS_METHOD,
          "zero_rule": ZERO_RULE, "int_choice": INT_CHOICE, "cold_base": COLD_BASE_USED, "orion_factor": ORION_FACTOR_USED,
          "taper_factor": TAPER_USED, "quantile_widening": QWIDEN, "final_fit": FINAL_FIT}
finished = time.strftime("%Y-%m-%d %H:%M:%S")
with open(RUN_DIR + "settings.json", "w", encoding="utf-8", newline="\n") as fh:
    json.dump({"run_id": RUN_ID, "status": "finished", "finished": finished, "published": PUBLISH, "options": OPTIONS,
               "chosen": CHOSEN, "metrics": RUN_METRICS}, fh, indent=2, default=to_json)
log_row = {"run_id": RUN_ID, "finished": finished, "RUN_EXPERIMENTS": RUN_EXPERIMENTS,
           "lgb_objective": GBM_CONFIG["params"].get("objective"), "rounds": ROUNDS, "final_rounds": R_FINAL,
           "EXTRA_PARAMS": json.dumps(EXTRA_PARAMS, sort_keys=True, default=to_json), "features": len(GBM_CONFIG["features"]),
           "cold_base": COLD_BASE_USED, "orion_factor": round(ORION_FACTOR_USED, 3),
           "taper_factor": None if TAPER_USED is None else round(float(TAPER_USED), 3), "quantile_fit": QUANTILE_FIT,
           **RUN_METRICS, "published": PUBLISH}
old_log = pd.read_csv(RUN_LOG) if os.path.exists(RUN_LOG) else None
run_log = pd.DataFrame([log_row]) if old_log is None else \
    pd.concat([old_log[old_log["run_id"].astype(str) != RUN_ID], pd.DataFrame([log_row])], ignore_index=True)
run_log.to_csv(RUN_LOG, index=False, lineterminator="\n")
missing = [n for n in PUBLISH_TO if not os.path.exists(RUN_DIR + n)]
assert not missing, f"files missing in {RUN_DIR}: {missing}"
if PUBLISH:
    for n, dst in PUBLISH_TO.items():
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(RUN_DIR + n, dst)
    print("Published to the default paths:", list(PUBLISH_TO.values()))
else:
    print("PUBLISH is False: the default paths still hold the last published run")
print(f"Run {RUN_ID} saved in {RUN_DIR} ({len(os.listdir(RUN_DIR))} files) | {RUN_LOG}: {len(run_log)} runs")
show = ["run_id", "finished", "RUN_EXPERIMENTS", "features", "lgb_objective", "rounds", "final_rounds", "EXTRA_PARAMS", "WAPE_backtest",
        "WAPE_holdout", "bias_backtest", "bias_holdout", "snaive_backtest", f"holdout_below_{QCOLS[0]}", f"holdout_below_{QCOLS[2]}",
        f"units_{QCOLS[1]}", "minutes", "published"]
display(run_log.sort_values("WAPE_backtest")[[c for c in show if c in run_log.columns]].set_index("run_id"))
''', heading="## 15. Run log and comparison")
md(RESULTS.get("summary", "## Summary for the pipeline step\n\nPending."))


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
