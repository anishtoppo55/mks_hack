"""Stage model: port of notebooks/05_modeling.ipynb, production path (RUN_EXPERIMENTS False).

Source: the code cells of .agents/tasks/task-modeling-notebook/build_modeling_notebook.py. `ModelRun` holds what
the notebook kept as globals; its methods are the cells, in notebook order, with the same logic:
setup and run_options (`__init__`), load, harness, baselines, intermittent, gbm_objectives (DEFAULT_OBJ only),
gbm_holdout, experiments (a) to (i) as they run without new fits (exp_setup, exp_macro, exp_year, exp_ramadan keep
their defaults; exp_trend, gbm_final, exp_dormant, exp_negative, exp_class, final_candidate run in full), the
bias_drift contribution check, save_backtest, final_fit, the six rules of section 10 (adj_eol, cold_lopo,
adj_cold, pred_taper, adj_orion, adj_dormant, adj_backorders), quantiles, hierarchy, submission and save_run.
Charts, display tables and print-only cells (breakdown, charts, forecast_charts, final_summary) are dropped.
The notebook asserts are kept as runtime checks recorded for reports/data_quality.json (stage "model").

Run options come from a JSON config (default celeris_forecast/configs/r5_level.json, the r5_level settings).
Fast mode sets ROUND_GRID to [10, 20] (and a fixed DEFAULT_ROUNDS to 20) exactly as dev_run.py does with
DEV_FAST=1, and uses the run tag `<RUN_TAG>_fast`.

Inputs (read through paths.upstream, see config.Paths): data/processed/features_train, features_test, features_pc_uplift,
clean_monthly, sku_master_clean (parquet), data/processed/cold_start_base.csv,
reports/features/feature_dictionary.csv, reports/eda/launch_curves.csv; from paths.raw_dir:
inventory_stockouts.csv, test.csv, sample_submission.csv.

Outputs (under paths.out_root): outputs/runs/<RUN_ID>/ (submission.csv, forecast_quantiles.csv,
backtest_metrics.csv, experiments.csv, gbm_fits.csv, backtest_predictions.parquet, settings.json),
outputs/runs/run_log.csv and, when PUBLISH is true, copies at outputs/submission.csv,
outputs/forecast_quantiles.csv, reports/modeling/{backtest_metrics,experiments,gbm_fits}.csv and
data/processed/backtest_predictions.parquet.
"""
import copy
import gc
import json
import os
import re
import shutil
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .quality import Checks

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
DEFAULT_CONFIG = CONFIG_DIR / "r5_level.json"

FOLDS = [pd.Timestamp(d) for d in ["2023-03-01", "2023-09-01", "2024-03-01", "2025-03-01"]]
BACKTEST, HOLDOUT = FOLDS[:3], FOLDS[3]
LAB = {B: B.strftime("%Y-%m") for B in FOLDS}
BT_LABELS, HO_LABEL = [LAB[B] for B in BACKTEST], LAB[HOLDOUT]
TEST_ORIGIN = pd.Timestamp("2026-10-01")
SERIES = ["SKU_ID", "Region"]
KEYS = ["Origin", "Date", "SKU_ID", "Region", "h"]
GT_COLS = ["fr_level_12", "fr_trend_12_24", "fam_trend_12_24", "reg_trend_12_24", "fr_share_12", "fr_share_change"]
LEVELS = ["Product_Family", "Region", "h", "h_bucket", "SB_Class_24"]
BT_COLS = KEYS + ["y", "Product_Family", "Powertrain_Application", "Customer_Name", "SB_Class_24", "dormant",
                  "si_famreg_t", "y_same_month", "roll_mean_12", "fam_trend_12_24", "fr_trend_12_24"]
ALPHAS = [0.1, 0.2, 0.3]
INT_CLASSES = ["intermittent", "lumpy"]
MARGIN = 0.001
COLD_MARGIN = 0.01
ORION_FALLBACK = 0.5
CS_ICE = "Chassis & Structural | ICE"
H_LABELS = ["1-3", "4-6", "7-12", "13-19"]
BUCKETS = {"ramp_m1_3": (0, 3), "ramp_m4_6": (3, 6), "ramp_m7_12": (6, 12), "ramp_m13_24": (12, 24)}
ZERO_RULES = ["EOL zero", "dormant zero", "too_few_orders zero"]
SUBMISSION_COLUMNS = ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]
N_TEST = 58_219
ROUND_ALIASES = {"num_iterations", "num_iteration", "n_iter", "num_tree", "num_trees", "num_round", "num_rounds", "nrounds",
                 "num_boost_round", "n_estimators", "max_iter", "early_stopping_round", "early_stopping_rounds", "early_stopping",
                 "n_iter_no_change"}
OPTION_KEYS = ["RUN_EXPERIMENTS", "DEFAULT_OBJ", "DEFAULT_ROUNDS", "ROUND_GRID", "ROUNDS_TOL", "EXTRA_PARAMS", "FINAL_ROUNDS",
               "COLD_BASE", "ORION_FACTOR", "PRED_TAPER_FACTOR", "QUANTILE_LEVELS", "QUANTILE_BINS", "QUANTILE_FIT", "RUN_TAG",
               "PUBLISH"]
PUBLISH_FILES = ["submission.csv", "forecast_quantiles.csv", "backtest_metrics.csv", "experiments.csv", "gbm_fits.csv",
                 "backtest_predictions.parquet"]


def log(msg):
    print(f"  [model] {msg}", flush=True)


# ---------------------------------------------------------------------------
# configuration
def load_config(path=None):
    """Read a model config JSON (default configs/r5_level.json)."""
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as fh:
        cfg = json.load(fh)
    missing = [k for k in OPTION_KEYS if k not in cfg.get("options", {})]
    if missing or "lgb_base_params" not in cfg or "objectives" not in cfg:
        raise ValueError(f"model config {path or DEFAULT_CONFIG}: missing {missing or 'lgb_base_params/objectives'}")
    return cfg


def resolve_options(cfg, mode="full", run_tag=None):
    """Run options of one run, in the order of the notebook's OPTIONS dict.

    Fast mode is the dev_run.py DEV_FAST=1 patch: ROUND_GRID = [10, 20], a fixed DEFAULT_ROUNDS is cut to 20
    (None is kept) and the run tag gets the suffix `_fast`. `run_tag` overrides the tag in both modes.
    """
    opts = copy.deepcopy(cfg["options"])
    if mode == "fast":
        fast = cfg.get("fast", {})
        opts["ROUND_GRID"] = list(fast.get("ROUND_GRID", [10, 20]))
        if opts["DEFAULT_ROUNDS"] is not None:
            opts["DEFAULT_ROUNDS"] = int(fast.get("DEFAULT_ROUNDS", 20))
        if opts["RUN_TAG"] is not None:
            opts["RUN_TAG"] = opts["RUN_TAG"] + fast.get("RUN_TAG_SUFFIX", "_fast")
    elif mode != "full":
        raise ValueError(f"unknown mode {mode!r}")
    if run_tag is not None:
        opts["RUN_TAG"] = run_tag
    return {k: opts[k] for k in OPTION_KEYS}


# ---------------------------------------------------------------------------
# metrics (harness cell)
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


def pick_rounds(g, tol):
    """Smallest round count whose pooled backtest WAPE is within tol of the best of this objective."""
    return int(g.loc[g["WAPE_pooled_backtest"] <= g["WAPE_pooled_backtest"].min() + tol, "rounds"].min())


def mi_of(ts):
    return (ts.year - 2019) * 12 + ts.month - 1


# ---------------------------------------------------------------------------
# intermittent methods (intermittent cell)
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


# ---------------------------------------------------------------------------
# rules (section 10), quantile band and submission: pure helpers used by ModelRun and the unit tests
class Adjustments:
    """The notebook's `adjust` function and its ADJUSTMENTS list, bound to the forecast frame `fc`."""

    def __init__(self, fc):
        self.fc = fc
        self.rows = []

    def adjust(self, rule, mask, new, note=""):
        fc = self.fc
        mask = np.asarray(mask, bool)
        before = float(fc.loc[mask, "f"].sum())
        fc.loc[mask, "f"] = np.asarray(new, float)[mask] if np.ndim(new) else float(new)
        after = float(fc.loc[mask, "f"].sum())
        fc.loc[mask, "rule"] = rule
        self.rows.append({"rule": rule, "rows": int(mask.sum()), "series": int(fc.loc[mask, SERIES].drop_duplicates().shape[0]),
                          "units_before": before, "units_after": after, "change": after - before, "note": note})
        log(f"{rule}: {int(mask.sum())} rows of {self.rows[-1]['series']} series, units {before:,.1f} -> {after:,.1f}")


def eol_rule(adj, after_eol):
    """Rule 1: rows after the SKU's EOL_Date (after_eol == 1) get 0. Returns the mask."""
    eol = (np.asarray(after_eol) == 1)
    adj.adjust("EOL zero", eol, 0.0, "after_eol == 1")
    return eol


def cold_start_forecast(nh, months_since_launch, share, base_row, ramp):
    """Rule 2: ramp(months since launch) x base x cold_split_share on the no_history rows, NaN elsewhere."""
    msl = np.asarray(months_since_launch, float)
    ramp_row = np.where(msl >= 0, ramp[np.clip(np.nan_to_num(msl), 0, 23).astype(int)], 0.0)
    return np.where(nh, ramp_row * np.asarray(base_row, float) * np.asarray(share, float), np.nan)


def orion_rule(adj, orion_flag, factor, note):
    """Rule 4: the Orion Driveline North America shutdown rows (orion_na_shutdown == 1) are multiplied by factor.

    Keeps the forecast before the factor in fc['f_pre_orion'] (used by the P90 bound). Returns the mask.
    """
    fc = adj.fc
    orion = (np.asarray(orion_flag) == 1)
    fc["f_pre_orion"] = fc["f"].copy()
    adj.adjust("Orion NA shutdown", orion, fc["f"].to_numpy() * factor, note)
    return orion


def backorder_check(adj, so, fc, te):
    """Rule 6: list the 2026-10 back-orders next to the 2026-11 forecast; nothing is added (they are 2026-10 demand)."""
    bo = so[(so["Date"] == "2026-10") & (so["Backordered_Units"] > 0)]
    nov = fc[fc["Date"] == "2026-11-01"].assign(roll_mean_12=te["roll_mean_12"], lag_0=te["lag_0"])
    bo_tab = bo.merge(nov[SERIES + ["roll_mean_12", "lag_0", "f_model", "f"]], on=SERIES, how="left")
    in_test = bo_tab["f"].notna()
    adj.rows.append({"rule": "back-orders (none added)", "rows": int(in_test.sum()), "series": int(in_test.sum()),
                     "units_before": float(bo_tab["f"].sum()), "units_after": float(bo_tab["f"].sum()), "change": 0.0,
                     "note": "2026-10 back-orders are 2026-10 demand"})
    return bo, bo_tab, in_test


def quantile_band(f, r_lo, r_hi):
    """P_lo, P50, P_hi from the point forecast and the ratios; P_lo is capped at P50 and P_hi floored at P50."""
    f = np.asarray(f, float)
    return np.minimum(f * r_lo, f), f, np.maximum(f * r_hi, f)


def round_units(values):
    """Plain rounding to whole units (int64), as for the submission and the quantile file."""
    return np.round(values).astype(np.int64)


def build_submission(test_keys, fc, after_eol, columns, checks=None):
    """Merge the integer forecast `fc['units']` onto the test.csv keys one to one, in test.csv order."""
    checks = checks or Checks("model")
    src_ = fc[["Date", "SKU_ID", "Region", "units"]].assign(Date=fc["Date"].dt.strftime("%Y-%m"), Region=fc["Region"].astype(str),
                                                            after_eol=np.asarray(after_eol))
    sub = test_keys.merge(src_, on=["Date", "SKU_ID", "Region"], how="left", validate="one_to_one")
    checks.check("submission: one row per test.csv key, no missing forecast",
                 len(sub) == len(test_keys) and sub["units"].notna().all(), [len(sub), int(sub["units"].isna().sum())],
                 [len(test_keys), 0])
    checks.check("submission: row order equals test.csv",
                 bool((sub[["Date", "SKU_ID", "Region"]].to_numpy() == test_keys.to_numpy()).all()), True, True)
    checks.check("submission: after-EOL rows are 0", bool((sub.loc[sub["after_eol"] == 1, "units"] == 0).all()),
                 int((sub["after_eol"] == 1).sum()))
    sub = sub.rename(columns={"units": "Units_Sold_Forecast"})[list(columns)]
    sub["Units_Sold_Forecast"] = sub["Units_Sold_Forecast"].astype(np.int64)
    checks.check("submission: columns and non-negative values",
                 list(sub.columns) == SUBMISSION_COLUMNS and bool((sub["Units_Sold_Forecast"] >= 0).all()),
                 list(sub.columns), SUBMISSION_COLUMNS)
    return sub


def validate_submission(sub, test_keys, sample=None):
    """Problems of a submission frame (empty list = valid): columns, rows and order of test.csv, integers >= 0, no NaN."""
    problems = []
    if list(sub.columns) != SUBMISSION_COLUMNS:
        problems.append(f"columns {list(sub.columns)} != {SUBMISSION_COLUMNS}")
        return problems
    if len(sub) != len(test_keys):
        problems.append(f"{len(sub)} rows, test.csv has {len(test_keys)}")
    elif not (sub[["Date", "SKU_ID", "Region"]].astype(str).to_numpy() == test_keys[["Date", "SKU_ID", "Region"]].astype(str).to_numpy()).all():
        problems.append("row order or keys differ from test.csv")
    if sub.isna().any().any():
        problems.append(f"{int(sub.isna().sum().sum())} missing values")
    u = sub["Units_Sold_Forecast"]
    if u.dtype.kind != "i":
        problems.append(f"Units_Sold_Forecast dtype {u.dtype} is not integer")
    elif (u < 0).any():
        problems.append(f"{int((u < 0).sum())} negative forecasts")
    if not sub["Date"].astype(str).str.fullmatch(r"\d{4}-\d{2}").all():
        problems.append("Date is not YYYY-MM")
    if sample is not None:
        if list(sample.columns) != SUBMISSION_COLUMNS:
            problems.append(f"sample_submission columns {list(sample.columns)}")
        else:
            # sample_submission.csv holds a few example rows; each of its keys must be a submission row
            k = ["Date", "SKU_ID", "Region"]
            have = pd.MultiIndex.from_frame(sample[k].astype(str)).isin(pd.MultiIndex.from_frame(sub[k].astype(str)))
            if not have.all():
                problems.append(f"{int((~have).sum())} sample_submission.csv keys missing from the submission")
    return problems


def to_json(o):
    return o.item() if hasattr(o, "item") else str(o)


# ---------------------------------------------------------------------------
class ModelRun:
    """One run of the 05_modeling production path. Attributes are the notebook globals."""

    def __init__(self, paths, options, cfg, checks):
        self.paths, self.checks = paths, checks
        self.T_START = time.time()
        self.RAW = paths.raw_dir
        self.OUT = paths.reports_modeling
        self.OUTPUTS = paths.outputs
        self.run_options(options, cfg)

    def check(self, name, passed, observed=None, expected=None, detail=""):
        return self.checks.check(name, passed, observed, expected, detail)

    # -- run_options -------------------------------------------------------
    def run_options(self, o, cfg):
        self.RUN_EXPERIMENTS = bool(o["RUN_EXPERIMENTS"])
        if self.RUN_EXPERIMENTS:
            raise NotImplementedError("the pipeline ports the RUN_EXPERIMENTS = False path only; use notebooks/05_modeling.ipynb")
        self.DEFAULT_OBJ, self.DEFAULT_ROUNDS = o["DEFAULT_OBJ"], o["DEFAULT_ROUNDS"]
        self.ROUND_GRID = sorted({int(k) for k in o["ROUND_GRID"]})
        self.ROUNDS_TOL, self.EXTRA_PARAMS, self.FINAL_ROUNDS = o["ROUNDS_TOL"], o["EXTRA_PARAMS"], o["FINAL_ROUNDS"]
        self.COLD_BASE, self.ORION_FACTOR, self.PRED_TAPER_FACTOR = o["COLD_BASE"], o["ORION_FACTOR"], o["PRED_TAPER_FACTOR"]
        self.QUANTILE_LEVELS, self.QUANTILE_BINS, self.QUANTILE_FIT = o["QUANTILE_LEVELS"], o["QUANTILE_BINS"], o["QUANTILE_FIT"]
        self.RUN_TAG, self.PUBLISH = o["RUN_TAG"], bool(o["PUBLISH"])
        self.BASE_PARAMS = dict(cfg["lgb_base_params"])
        self.OBJECTIVES = {k: dict(v) for k, v in cfg["objectives"].items()}
        ql = self.QUANTILE_LEVELS
        ok = (self.DEFAULT_OBJ in ("tweedie", "poisson", "l2_log1p") and (self.DEFAULT_ROUNDS is None or self.DEFAULT_ROUNDS > 0)
              and self.ROUND_GRID and self.ROUND_GRID[0] > 0 and self.ROUNDS_TOL >= 0
              and (self.FINAL_ROUNDS is None or self.FINAL_ROUNDS > 0)
              and isinstance(self.EXTRA_PARAMS, dict) and not set(self.EXTRA_PARAMS) & ROUND_ALIASES
              and self.COLD_BASE in (None, "base_plain", "base_taper", "base_family_norm")
              and len(ql) == 3 and ql[1] == 0.5 and ql[0] < 0.5 < ql[2] and self.QUANTILE_FIT in ("backtest", "all"))
        self.check("run options valid", ok, {k: o[k] for k in ["DEFAULT_OBJ", "DEFAULT_ROUNDS", "ROUND_GRID", "QUANTILE_FIT"]},
                   detail="rounds must be set with ROUND_GRID, DEFAULT_ROUNDS or FINAL_ROUNDS, not in EXTRA_PARAMS")
        self.QCOLS = [f"P{round(q * 100)}" for q in ql]
        self.RUN_ID = self.RUN_TAG or time.strftime("run_%Y%m%d_%H%M%S")
        self.check("run id valid", re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", str(self.RUN_ID)) is not None, self.RUN_ID,
                   detail="RUN_TAG: letters, digits, '_', '.' and '-' only")
        self.RUNS_DIR = self.OUTPUTS / "runs"
        self.RUN_DIR = self.RUNS_DIR / self.RUN_ID
        self.RUN_LOG = self.RUNS_DIR / "run_log.csv"
        os.makedirs(self.RUN_DIR, exist_ok=True)
        self.SUBMISSION_PATH = self.RUN_DIR / "submission.csv"
        self.QUANTILES_PATH = self.RUN_DIR / "forecast_quantiles.csv"
        self.PUBLISH_TO = {"submission.csv": self.OUTPUTS / "submission.csv",
                           "forecast_quantiles.csv": self.OUTPUTS / "forecast_quantiles.csv",
                           "backtest_metrics.csv": self.OUT / "backtest_metrics.csv", "experiments.csv": self.OUT / "experiments.csv",
                           "gbm_fits.csv": self.OUT / "gbm_fits.csv",
                           "backtest_predictions.parquet": self.paths.data_processed / "backtest_predictions.parquet"}
        self.OPTIONS = dict(RUN_EXPERIMENTS=self.RUN_EXPERIMENTS, DEFAULT_OBJ=self.DEFAULT_OBJ, DEFAULT_ROUNDS=self.DEFAULT_ROUNDS,
                            ROUND_GRID=self.ROUND_GRID, ROUNDS_TOL=self.ROUNDS_TOL, EXTRA_PARAMS=self.EXTRA_PARAMS,
                            FINAL_ROUNDS=self.FINAL_ROUNDS, COLD_BASE=self.COLD_BASE, ORION_FACTOR=self.ORION_FACTOR,
                            PRED_TAPER_FACTOR=self.PRED_TAPER_FACTOR, QUANTILE_LEVELS=self.QUANTILE_LEVELS,
                            QUANTILE_BINS=self.QUANTILE_BINS, QUANTILE_FIT=self.QUANTILE_FIT, RUN_TAG=self.RUN_TAG, PUBLISH=self.PUBLISH)
        with open(self.RUN_DIR / "settings.json", "w", encoding="utf-8", newline="\n") as fh:
            json.dump({"run_id": self.RUN_ID, "status": "started", "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "options": self.OPTIONS}, fh, indent=2, default=to_json)
        log(f"run {self.RUN_ID}: ROUND_GRID {self.ROUND_GRID}, files go to {self.RUN_DIR}")

    # -- load ----------------------------------------------------------------
    def load(self):
        tr = self.tr = pd.read_parquet(self.paths.upstream("data/processed/features_train.parquet"))
        te = self.te = pd.read_parquet(self.paths.upstream("data/processed/features_test.parquet"))
        fdict = pd.read_csv(self.paths.upstream("reports/features/feature_dictionary.csv"))
        for name, cols in [("features_train", tr.columns), ("features_test", te.columns), ("feature_dictionary.csv", fdict["column"])]:
            miss = [c for c in GT_COLS if c not in set(cols)]
            self.check(f"{name} has the group-trend columns", not miss, miss, [], "run the features stage first")
        self.GROUPS = fdict.groupby("group")["column"].apply(list).to_dict()
        self.FEATURES_ALL = [c for c, g in zip(fdict["column"], fdict["group"]) if g not in ("key", "target")] + ["h", "Region"]
        self.FEATURES = [c for c in self.FEATURES_ALL if c != "year"]
        self.CATEG = [c for c in self.FEATURES_ALL if str(tr[c].dtype) == "category"]
        self.check("feature table sizes", len(tr) == 1_040_076 and len(te) == N_TEST and tr["Origin"].nunique() == 22,
                   [len(tr), len(te), int(tr["Origin"].nunique())], [1_040_076, N_TEST, 22])
        f64 = [c for c in tr.columns if tr[c].dtype == np.float64]
        self.check("features_train has no float64 column", not f64, f64, [])
        self.check("group-trend columns are model features", set(GT_COLS) <= set(self.FEATURES), len(self.FEATURES))
        log(f"features_train {len(tr):,} x {tr.shape[1]}, features_test {len(te):,} x {te.shape[1]}, "
            f"{len(self.FEATURES)} model features")

    # -- harness -------------------------------------------------------------
    def train_mask(self, B, wcol="w_train", ycol="y"):
        tr = self.tr
        return (tr["Date"] <= B) & (tr[wcol] == 1) & tr[ycol].notna()

    def harness(self):
        tr = self.tr
        bt = self.bt = tr.loc[tr["Origin"].isin(FOLDS) & (tr["w_train"] == 1) & tr["y"].notna(), BT_COLS].copy()
        bt["fold"] = bt["Origin"].dt.strftime("%Y-%m")
        bt["h_bucket"] = pd.cut(bt["h"], [0, 3, 6, 12, 19], labels=["1-3", "4-6", "7-12", "13-19"])
        self.SCORE_IDX = {B: bt.index[bt["Origin"] == B] for B in FOLDS}
        late = []
        for B in FOLDS:
            m = self.train_mask(B)
            if not tr.loc[m, "Date"].max() <= B:
                late.append(LAB[B])
        self.check("no training row of any fold has Date > fold origin", not late, late, [])
        log(f"scored rows over the 4 folds: {len(bt):,}")

    def baselines(self):
        bt = self.bt
        bt["f_snaive"] = bt["y_same_month"].fillna(bt["roll_mean_12"]).fillna(0).astype(np.float32)
        bt["f_ma12"] = bt["roll_mean_12"].fillna(0).astype(np.float32)

    # -- intermittent ----------------------------------------------------------
    def intermittent(self):
        bt = self.bt
        cm = self.cm = pd.read_parquet(self.paths.upstream("data/processed/clean_monthly.parquet"),
                                       columns=["Date", "SKU_ID", "Region", "Product_Family", "Units_Demand", "Likely_Zero_Order",
                                                "Is_COVID", "Is_One_Off_Order", "Possible_Constraint", "Was_Negative"])
        cm["y"] = cm["Units_Demand"]
        cm.loc[cm["Likely_Zero_Order"], "y"] = 0.0
        cm["y_hist"] = cm["y"].where(~(cm["Is_COVID"] | cm["Is_One_Off_Order"] | cm["Possible_Constraint"]))
        cm["mi"] = (cm["Date"].dt.year - 2019) * 12 + cm["Date"].dt.month - 1
        sid_tab = cm[SERIES].drop_duplicates().sort_values(SERIES).reset_index(drop=True)
        sid_tab["sid"] = np.arange(len(sid_tab))
        cm = self.cm = cm.merge(sid_tab, on=SERIES, how="left")
        self.sid_tab = sid_tab
        NS, NM = len(sid_tab), int(cm["mi"].max()) + 1
        Yh = self.Yh = np.full((NS, NM), np.nan)
        Yh[cm["sid"].to_numpy(), cm["mi"].to_numpy()] = cm["y_hist"].to_numpy()
        bt["sid"] = bt[SERIES].astype(str).merge(sid_tab, on=SERIES, how="left")["sid"].to_numpy()
        self.check("every scored row has a series id", bool(bt["sid"].notna().all()), int(bt["sid"].isna().sum()), 0)

        cand = {}
        for a in ALPHAS:
            for B in FOLDS:
                o, idx = mi_of(B), self.SCORE_IDX[B]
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
                              "WAPE_backtest": wape(bt.loc[sel, "y"], cand.loc[sel, c]),
                              "bias_backtest": bias(bt.loc[sel, "y"], cand.loc[sel, c])} for c in cand.columns])
        self.INT_CHOICE = {}
        for meth, g in grid.groupby("method"):
            best = g.loc[g["WAPE_backtest"].idxmin()]
            self.INT_CHOICE[meth] = (float(best["alpha"]), best["variant"])
            bt[f"f_{meth}"] = cand[f"{meth}|{best['alpha']}|{best['variant']}"].astype(np.float32)
        del cand
        log(f"Croston/SBA/TSB choice: {self.INT_CHOICE}")

    # -- GBM ---------------------------------------------------------------------
    def gbm_params(self, obj):
        """LightGBM parameters of one fit: fixed parameters, then the objective, then EXTRA_PARAMS (the run options win)."""
        return {**self.BASE_PARAMS, **self.OBJECTIVES[obj], **self.EXTRA_PARAMS}

    def design(self, idx, feats, uplift=False):
        X = self.tr.loc[idx, feats]
        if uplift:
            X = X.copy()
            common = idx.intersection(self.ELA_IDX)
            for c in self.PC_COLS:
                if c in feats:
                    X.loc[common, c] = self.pc_tr.loc[common, c]
        return X

    def fit_predict(self, B, feats, obj, rounds, uplift=False, check=None):
        """Train on rows with Date <= B and predict the scored rows of fold B (after each round count in check)."""
        tr = self.tr
        t = time.time()
        m = self.train_mask(B, "w_train_pc", "y_pc_uplift") if uplift else self.train_mask(B)
        idx = tr.index[m]
        self.check(f"fit {LAB[B]}: no training row after the origin", tr.loc[idx, "Date"].max() <= B,
                   f"{tr.loc[idx, 'Date'].max():%Y-%m}", f"<= {LAB[B]}")
        y = tr.loc[idx, "y_pc_uplift" if uplift else "y"].to_numpy(np.float64)
        ds = lgb.Dataset(self.design(idx, feats, uplift), np.log1p(y) if obj == "l2_log1p" else y,
                         categorical_feature=[c for c in feats if c in self.CATEG])
        booster = lgb.train(self.gbm_params(obj), ds, rounds)
        del ds
        Xs = self.design(self.SCORE_IDX[B], feats, uplift)
        out = {}
        for k in (check or [rounds]):
            p = booster.predict(Xs, num_iteration=k)
            out[k] = np.clip(np.expm1(p) if obj == "l2_log1p" else p, 0, None).astype(np.float32)
        self.FIT_LOG.append({"fold": LAB[B], "objective": obj, "rounds": rounds, "uplift": uplift, "features": len(feats),
                             "train_rows": len(idx), "seconds": round(time.time() - t, 1)})
        log(f"fit {LAB[B]} {obj} {rounds} rounds: {len(idx):,} rows, {self.FIT_LOG[-1]['seconds']}s")
        return out, booster

    def gbm_objectives(self):
        tr, bt = self.tr, self.bt
        pc = self.pc = pd.read_parquet(self.paths.upstream("data/processed/features_pc_uplift.parquet"))
        pc_tr = pc[pc["Origin"] < TEST_ORIGIN]
        ELA_IDX = self.ELA_IDX = tr.index[tr["Product_Family"] == "Electrical Assemblies"]
        aligned = (len(ELA_IDX) == len(pc_tr) and (tr.loc[ELA_IDX, "h"].to_numpy() == pc_tr["h"].to_numpy()).all()
                   and (tr.loc[ELA_IDX, "SKU_ID"].astype(str).to_numpy() == pc_tr["SKU_ID"].astype(str).to_numpy()).all()
                   and (tr.loc[ELA_IDX, "Date"].to_numpy() == pc_tr["Date"].to_numpy()).all())
        self.check("features_pc_uplift aligned with the Electrical Assemblies training rows", bool(aligned),
                   [len(ELA_IDX), len(pc_tr)])
        self.pc_tr = pc_tr.set_axis(ELA_IDX)
        self.PC_COLS = [c for c in pc.columns if c not in KEYS]
        self.check("features_pc_uplift has the group-trend columns except reg_trend_12_24",
                   set(GT_COLS) - {"reg_trend_12_24"} <= set(self.PC_COLS) and "reg_trend_12_24" not in self.PC_COLS)
        self.FIT_LOG = []
        OBJ_RUN = [self.DEFAULT_OBJ]
        CHECK_RUN = self.ROUND_GRID if self.DEFAULT_ROUNDS is None else [self.DEFAULT_ROUNDS]
        obj_pred = self.obj_pred = {}
        for obj in OBJ_RUN:
            for B in BACKTEST:
                out, _ = self.fit_predict(B, self.FEATURES, obj, max(CHECK_RUN), check=CHECK_RUN)
                for k, p in out.items():
                    obj_pred[(obj, k, B)] = p
        yb = np.concatenate([bt.loc[self.SCORE_IDX[B], "y"].to_numpy() for B in BACKTEST])
        rows = []
        for obj in OBJ_RUN:
            for k in CHECK_RUN:
                fb = np.concatenate([obj_pred[(obj, k, B)] for B in BACKTEST])
                r = {"objective": obj, "rounds": k, "WAPE_pooled_backtest": wape(yb, fb), "bias_pooled_backtest": bias(yb, fb)}
                r.update({LAB[B]: wape(bt.loc[self.SCORE_IDX[B], "y"], obj_pred[(obj, k, B)]) for B in BACKTEST})
                rows.append(r)
        obj_tab = self.obj_tab = pd.DataFrame(rows)
        self.OBJ = obj_tab.loc[obj_tab["WAPE_pooled_backtest"].idxmin(), "objective"]
        self.ROUNDS = pick_rounds(obj_tab[obj_tab["objective"] == self.OBJ], self.ROUNDS_TOL)
        best = obj_tab[(obj_tab["objective"] == self.OBJ) & (obj_tab["rounds"] == self.ROUNDS)].iloc[0]
        for obj in OBJ_RUN:
            k_best = pick_rounds(obj_tab[obj_tab["objective"] == obj], self.ROUNDS_TOL)
            bt[f"f_gbm_{obj}"] = np.float32(np.nan)
            for B in BACKTEST:
                bt.loc[self.SCORE_IDX[B], f"f_gbm_{obj}"] = obj_pred[(obj, k_best, B)]
        log(f"chosen: objective {self.OBJ}, {self.ROUNDS} rounds (pooled backtest WAPE {best['WAPE_pooled_backtest']:.4f})")

    def gbm_holdout(self):
        bt = self.bt
        out, self.booster_ho = self.fit_predict(HOLDOUT, self.FEATURES, self.OBJ, self.ROUNDS)
        bt["f_gbm"] = np.float32(np.nan)
        for B in BACKTEST:
            bt.loc[self.SCORE_IDX[B], "f_gbm"] = self.obj_pred[(self.OBJ, self.ROUNDS, B)]
        bt.loc[self.SCORE_IDX[HOLDOUT], "f_gbm"] = out[self.ROUNDS]
        del self.obj_pred

    # -- experiments -------------------------------------------------------------
    def run_variant(self, col, feats, uplift=False, folds=BACKTEST):
        bt = self.bt
        bt[col] = np.float32(np.nan)
        for B in folds:
            out, _ = self.fit_predict(B, feats, self.OBJ, self.ROUNDS, uplift=uplift)
            bt.loc[self.SCORE_IDX[B], col] = out[self.ROUNDS]

    def judge(self, cols, mask=None, labels=BT_LABELS):
        bt = self.bt
        d = bt[(mask if mask is not None else True) & bt["fold"].isin(labels)]
        return {c: (wape(d["y"], d[c]), bias(d["y"], d[c]), int(len(d)), float(d["y"].sum())) for c in cols}

    def record(self, experiment, variants, scope, default, mask=None):
        """variants: {label: column}; default: label of the default variant. Returns the chosen label."""
        res = self.judge(list(variants.values()), mask)
        w0 = res[variants[default]][0]
        best = min(variants, key=lambda v: res[variants[v]][0])
        chosen = best if res[variants[best]][0] < w0 - MARGIN else default
        for v, c in variants.items():
            w, b, n, a = res[c]
            dec = ("kept" if v == chosen else "dropped") + f" (WAPE {w:.4f} vs default {w0:.4f}, diff {w - w0:+.4f})"
            self.EXPERIMENTS.append({"experiment": experiment, "variant": v, "scope": scope, "folds": ", ".join(BT_LABELS),
                                     "WAPE": w, "bias": b, "rows": n, "actual": a, "decision": dec})
        return chosen

    def experiments_defaults(self):
        """exp_setup, exp_macro, exp_year, exp_ramadan with RUN_EXPERIMENTS False: no fits, the defaults are kept."""
        self.EXPERIMENTS = []
        self.CH_UPLIFT = "mask (default)"
        self.MACRO = self.GROUPS["macro"]
        self.CH_MACRO = "all macro (default)"
        self.CH_YEAR = "year off (default)"
        self.CH_RAMADAN = "ramadan on (default)"

    def exp_trend(self):
        bt, sid_tab, cm, Yh = self.bt, self.sid_tab, self.cm, self.Yh
        pt_map = pd.read_parquet(self.paths.upstream("data/processed/sku_master_clean.parquet"),
                                 columns=["SKU_ID", "Powertrain_Application"]).set_index("SKU_ID")["Powertrain_Application"]
        sid_tab["fp"] = sid_tab["SKU_ID"].map(cm.groupby("SKU_ID")["Product_Family"].first()) + " | " + sid_tab["SKU_ID"].map(pt_map)
        self.fp_codes, self.fp_names = pd.factorize(sid_tab["fp"])
        bt["fp"] = sid_tab["fp"].to_numpy()[bt["sid"].astype(int)]
        bt["trend_r"] = np.nan
        for B in FOLDS:
            r = self.fp_ratio(mi_of(B))
            bt.loc[self.SCORE_IDX[B], "trend_r"] = r[self.fp_codes[bt.loc[self.SCORE_IDX[B], "sid"].astype(int)]]
        bt["f_gbm_trend"] = (bt["f_gbm"] * bt["trend_r"] ** (bt["h"] / 12)).astype(np.float32)
        bt["f_gbm_trend_half"] = (bt["f_gbm"] * bt["trend_r"] ** (bt["h"] / 24)).astype(np.float32)
        self.cs_ice = bt["fp"] == CS_ICE
        self.CH_TREND = self.record("(e) Chassis & Structural ICE trend",
                                    {"no trend (default)": "f_gbm", "full trend r^(h/12)": "f_gbm_trend",
                                     "half trend r^(h/24)": "f_gbm_trend_half"},
                                    "Chassis & Structural ICE rows", "no trend (default)", mask=self.cs_ice)

    def fp_ratio(self, o):
        Yh, fp_codes, fp_names = self.Yh, self.fp_codes, self.fp_names
        last, prev = Yh[:, o - 11:o + 1], Yh[:, o - 23:o - 11]
        both = ~np.isnan(last) & ~np.isnan(prev)
        num = np.bincount(fp_codes, weights=np.where(both, last, 0).sum(1), minlength=len(fp_names))
        den = np.bincount(fp_codes, weights=np.where(both, prev, 0).sum(1), minlength=len(fp_names))
        return np.clip(np.where(den > 0, num / den, 1.0), 0.8, 1.2)

    def gbm_final(self):
        bt = self.bt
        feats_final = list(self.FEATURES)
        if self.CH_MACRO == "no macro":
            feats_final = [c for c in feats_final if c not in self.MACRO]
        elif self.CH_MACRO == "macro without family lead":
            feats_final = [c for c in feats_final if c not in ("family_lead_macro", "family_lead_sign")]
        if self.CH_YEAR == "year on":
            feats_final.append("year")
        if self.CH_RAMADAN == "ramadan off":
            feats_final.remove("ramadan_share")
        self.UPLIFT = self.CH_UPLIFT == "x1.28 uplift"
        self.TREND = {"no trend (default)": None, "full trend r^(h/12)": 12, "half trend r^(h/24)": 24}[self.CH_TREND]
        changed = feats_final != self.FEATURES or self.UPLIFT
        if changed:
            self.run_variant("f_gbm_final", feats_final, uplift=self.UPLIFT, folds=FOLDS)
        else:
            bt["f_gbm_final"] = bt["f_gbm"]
        if self.TREND:
            bt["f_gbm_final"] = np.where(self.cs_ice, bt["f_gbm_final"] * bt["trend_r"] ** (bt["h"] / self.TREND),
                                         bt["f_gbm_final"]).astype(np.float32)
        self.GBM_CONFIG = {"objective": self.OBJ, "params": self.gbm_params(self.OBJ), "rounds": self.ROUNDS,
                           "features": feats_final, "uplift": self.UPLIFT, "trend_chassis_ice": self.TREND}

    def exp_dormant(self):
        bt, tr = self.bt, self.tr
        bt["f_zero"] = np.float32(0.0)
        tfo = bt["SB_Class_24"] == "too_few_orders"
        ch = self.record("(f) too_few_orders rule", {"model forecast (default)": "f_gbm_final", "zero forecast": "f_zero"},
                         "too_few_orders rows", "model forecast (default)", mask=tfo)
        self.ZERO_RULE = {"too_few_orders": ch == "zero forecast"}
        dm = (tr["dormant"] == 1) & (tr["Origin"] > HOLDOUT) & (tr["w_train"] == 1) & tr["y"].notna()
        p_dm = self.booster_ho.predict(tr.loc[dm, self.FEATURES])
        f_dm = np.clip(np.expm1(p_dm) if self.OBJ == "l2_log1p" else p_dm, 0, None)
        a_dm = tr.loc[dm, "y"].to_numpy(float)
        err_model, err_zero = np.abs(a_dm - f_dm).sum(), np.abs(a_dm).sum()
        self.ZERO_RULE["dormant"] = bool(err_zero < err_model)
        for v, e, fsum in [("model forecast (default)", err_model, f_dm.sum()), ("zero forecast", err_zero, 0.0)]:
            self.EXPERIMENTS.append({"experiment": "(f) dormant rule", "variant": v, "scope": "dormant rows, origins 2025-09 to 2026-09",
                                     "folds": "holdout model", "WAPE": np.nan, "bias": np.nan, "rows": int(dm.sum()),
                                     "actual": float(a_dm.sum()),
                                     "decision": ("kept" if (v == "zero forecast") == self.ZERO_RULE["dormant"] else "dropped") +
                                     f" (absolute error {e:,.1f} units, forecast {fsum:,.1f} vs actual {a_dm.sum():,.0f})"})
        self.grp_masks = {"dormant": bt["dormant"] == 1, "too_few_orders": tfo}
        log(f"zero rules: {self.ZERO_RULE}")

    def exp_negative(self):
        bt, tr, cm = self.bt, self.tr, self.cm
        wn = cm.loc[cm["Was_Negative"], ["Date", "SKU_ID", "Region"]].assign(wn=1)
        bt["was_negative"] = bt[["Date"] + SERIES].astype({"SKU_ID": str, "Region": str}).merge(
            wn, on=["Date"] + SERIES, how="left")["wn"].fillna(0).to_numpy()
        wnm = bt["was_negative"] == 1
        inc, exc = self.judge(["f_gbm_final"]), self.judge(["f_gbm_final"], ~wnm)
        for lab, r in [("included (abs, default)", inc), ("excluded (mask)", exc)]:
            w, b, n, a = r["f_gbm_final"]
            self.EXPERIMENTS.append({"experiment": "(g) Was_Negative scoring", "variant": lab, "scope": "all scored rows",
                                     "folds": ", ".join(BT_LABELS), "WAPE": w, "bias": b, "rows": n, "actual": a,
                                     "decision": "kept abs as in 02_cleaning" if lab.startswith("included") else
                                     "not used: changes the score by " f"{w - inc['f_gbm_final'][0]:+.5f} only"})
        thm = (bt["SKU_ID"] == "THM-044") & (bt["Region"] == "Latin America")
        self.EXPERIMENTS.append({"experiment": "(g) THM-044 one-off order", "variant": "exclude (02/04 default)",
                                 "scope": "THM-044 Latin America rows", "folds": "all 4",
                                 "WAPE": wape(bt.loc[thm, "y"], bt.loc[thm, "f_gbm_final"]),
                                 "bias": bias(bt.loc[thm, "y"], bt.loc[thm, "f_gbm_final"]), "rows": int(thm.sum()),
                                 "actual": float(bt.loc[thm, "y"].sum()),
                                 "decision": "kept exclude: no scored target is 2021-03 and the cap variant would need a 04 rebuild"})

    def exp_class(self):
        bt = self.bt
        self.CLASS_METHOD, self.BLEND_WITH = {}, {}
        for cls in INT_CLASSES:
            mk = bt["SB_Class_24"] == cls
            j = self.judge(["f_croston", "f_sba", "f_tsb"], mk)
            best_int = min(j, key=lambda c: j[c][0])
            self.BLEND_WITH[cls] = best_int
            bcol = f"f_blend_{cls}"
            bt[bcol] = np.where(mk, 0.5 * bt["f_gbm_final"] + 0.5 * bt[best_int], np.nan).astype(np.float32)
            variants = {"GBM (default)": "f_gbm_final", "Croston": "f_croston", "SBA": "f_sba", "TSB": "f_tsb",
                        f"blend GBM + {best_int[2:]}": bcol}
            ch = self.record(f"(h) method for {cls}", variants, f"{cls} rows", "GBM (default)", mask=mk)
            self.CLASS_METHOD[cls] = variants[ch]
        log(f"method per class: {self.CLASS_METHOD}")

    def final_candidate(self):
        bt = self.bt
        bt["f_final"] = bt["f_gbm_final"]
        for cls, col in self.CLASS_METHOD.items():
            mk = bt["SB_Class_24"] == cls
            bt.loc[mk, "f_final"] = bt.loc[mk, col]
        for g, use in self.ZERO_RULE.items():
            if use:
                bt.loc[self.grp_masks[g], "f_final"] = 0.0
        bt["f_final"] = bt["f_final"].astype(np.float32)
        bt["f_final_round"] = np.round(bt["f_final"]).astype(np.float32)
        r = self.judge(["f_final", "f_final_round"])
        w0 = r["f_final"][0]
        for v, c in [("unrounded", "f_final"), ("rounded to integers", "f_final_round")]:
            self.EXPERIMENTS.append({"experiment": "(i) integer rounding", "variant": v, "scope": "all scored rows",
                                     "folds": ", ".join(BT_LABELS), "WAPE": r[c][0], "bias": r[c][1], "rows": r[c][2],
                                     "actual": r[c][3],
                                     "decision": "reference (model output)" if c == "f_final" else
                                     f"kept: the submission must be integers; plain rounding changes WAPE by {r[c][0] - w0:+.5f}"})

    def bias_drift(self):
        """The assert of the bias_drift cell: family contributions add up to the fold bias (the tables are display-only)."""
        bt = self.bt
        fold_cols = BT_LABELS + [HO_LABEL]
        in_bt = bt["fold"].isin(BT_LABELS)
        fold_bias = fold_table(bt, ["f_final", "f_snaive"], "bias")
        bad = []
        for fl, d in [(fl, bt[bt["fold"] == fl]) for fl in fold_cols] + [("pooled_backtest", bt[in_bt])]:
            g = metrics(d, "f_final", "Product_Family")
            contrib = ((g["forecast"] - g["actual"]) / d["y"].sum()).sum()
            if not abs(contrib - fold_bias.loc["f_final", fl]) < 1e-6:
                bad.append(fl)
        self.check("bias: family contributions add up to the fold bias", not bad, bad, [])

    # -- save_backtest -------------------------------------------------------------
    def save_backtest(self):
        bt = self.bt
        MODELS = ["f_snaive", "f_ma12", "f_croston", "f_sba", "f_tsb", "f_gbm_tweedie", "f_gbm_poisson", "f_gbm_l2_log1p", "f_gbm",
                  "f_gbm_final", "f_final", "f_final_round"]
        MODELS = [m for m in MODELS if m in bt.columns]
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
        bm.to_csv(self.RUN_DIR / "backtest_metrics.csv", index=False, lineterminator="\n")
        pd.DataFrame(self.EXPERIMENTS).to_csv(self.RUN_DIR / "experiments.csv", index=False, lineterminator="\n")
        pd.DataFrame(self.FIT_LOG).to_csv(self.RUN_DIR / "gbm_fits.csv", index=False, lineterminator="\n")
        keep = KEYS + ["fold", "y", "Product_Family", "Powertrain_Application", "Customer_Name", "SB_Class_24", "h_bucket", "dormant",
                       "was_negative"] + MODELS
        bp = bt[keep].copy()
        for c in MODELS + ["y"]:
            bp[c] = bp[c].astype(np.float32)
        bp.to_parquet(self.RUN_DIR / "backtest_predictions.parquet", index=False)
        chk = bm[(bm["model"] == "final") & (bm["fold"] == "pooled_all") & (bm["level"] == "overall")].iloc[0]
        self.check("backtest_metrics: pooled final WAPE equals the predictions", abs(chk["WAPE"] - wape(bp["y"], bp["f_final"])) < 1e-9,
                   float(chk["WAPE"]))
        self.backtest_rows = len(bp)
        del bp, bm
        log(f"backtest saved: {self.backtest_rows:,} rows, {len(self.EXPERIMENTS)} experiment rows, {len(self.FIT_LOG)} fits")

    # -- final fit -------------------------------------------------------------------
    def final_fit(self):
        tr, te, GBM_CONFIG = self.tr, self.te, self.GBM_CONFIG
        t0 = time.time()
        F_FINAL, UP = GBM_CONFIG["features"], GBM_CONFIG["uplift"]
        self.R_FINAL = R_FINAL = int(self.FINAL_ROUNDS or GBM_CONFIG["rounds"])
        self.check("test table is the 2026-10 origin", len(te) == N_TEST and bool((te["Origin"] == TEST_ORIGIN).all()), len(te), N_TEST)
        m_fit = self.train_mask(TEST_ORIGIN, "w_train_pc", "y_pc_uplift") if UP else self.train_mask(TEST_ORIGIN)
        idx_fit = tr.index[m_fit]
        self.check("final fit: no training row after the test origin", tr.loc[idx_fit, "Date"].max() <= TEST_ORIGIN,
                   f"{tr.loc[idx_fit, 'Date'].max():%Y-%m}", "<= 2026-10")
        y_fit = tr.loc[idx_fit, "y_pc_uplift" if UP else "y"].to_numpy(np.float64)
        ds = lgb.Dataset(self.design(idx_fit, F_FINAL, UP), np.log1p(y_fit) if GBM_CONFIG["objective"] == "l2_log1p" else y_fit,
                         categorical_feature=[c for c in F_FINAL if c in self.CATEG])
        booster_final = lgb.train(GBM_CONFIG["params"], ds, R_FINAL)
        del ds, y_fit
        gc.collect()
        self.FINAL_FIT = {"train_rows": len(idx_fit), "train_origins": int(tr.loc[idx_fit, "Origin"].nunique()),
                          "last_train_date": f"{tr.loc[idx_fit, 'Date'].max():%Y-%m}", "rounds": R_FINAL, "features": len(F_FINAL),
                          "lgb_objective": booster_final.params.get("objective"), "seconds": round(time.time() - t0, 1)}
        self.FIT_LOG.append({"fold": "final 2026-10", "objective": GBM_CONFIG["objective"], "rounds": R_FINAL, "uplift": UP,
                             "features": len(F_FINAL), "train_rows": len(idx_fit), "seconds": self.FINAL_FIT["seconds"]})
        log(f"final fit: {self.FINAL_FIT}")

        X_te = te[F_FINAL].copy()
        if UP:
            pc = self.pc
            pc_te = pc[pc["Origin"] == TEST_ORIGIN].reset_index(drop=True)
            kk = lambda d: d[KEYS].astype({"SKU_ID": str, "Region": str})
            pos = kk(te).merge(kk(pc_te).assign(_r=np.arange(len(pc_te))), on=KEYS, how="left")["_r"].to_numpy()
            hit = ~np.isnan(pos)
            self.check("uplift: every Electrical Assemblies test row matched",
                       hit.sum() == len(pc_te) == int((te["Product_Family"] == "Electrical Assemblies").sum()), int(hit.sum()))
            for c in self.PC_COLS:
                if c in F_FINAL:
                    X_te.loc[X_te.index[hit], c] = pc_te[c].to_numpy()[pos[hit].astype(int)]
        p_te = booster_final.predict(X_te)
        del X_te, booster_final
        gc.collect()
        FC_COLS = ["Date", "SKU_ID", "Region", "h", "Product_Family", "Customer_Name", "Sales_Channel", "Powertrain_Application",
                   "SB_Class_24"]
        fc = self.fc = te[FC_COLS].copy()
        for c in FC_COLS:
            if c not in ("Date", "h"):
                fc[c] = fc[c].astype(str)
        fc["f_model"] = np.clip(np.expm1(p_te) if GBM_CONFIG["objective"] == "l2_log1p" else p_te, 0, None)

        if GBM_CONFIG["trend_chassis_ice"]:
            r_cs = float(self.fp_ratio(mi_of(TEST_ORIGIN))[self.fp_names.get_loc(CS_ICE)])
            cs_te = ((fc["Product_Family"] + " | " + fc["Powertrain_Application"]) == CS_ICE).to_numpy()
            fc.loc[cs_te, "f_model"] *= r_cs ** (fc.loc[cs_te, "h"] / GBM_CONFIG["trend_chassis_ice"])

        sid_str = self.sid_tab[SERIES + ["sid"]].astype({"SKU_ID": str, "Region": str})
        self.te_sid = fc[SERIES].merge(sid_str, on=SERIES, how="left")["sid"].to_numpy(float)
        for cls, col in self.CLASS_METHOD.items():
            if col == "f_gbm_final":
                continue
            mk = (fc["SB_Class_24"] == cls).to_numpy()
            alt = (0.5 * fc["f_model"].to_numpy() + 0.5 * self.int_forecast_test(self.BLEND_WITH[cls]) if col.startswith("f_blend")
                   else self.int_forecast_test(col))
            fc.loc[mk, "f_model"] = alt[mk]
        fc["f"] = fc["f_model"].astype(float)
        fc["rule"] = "model"
        self.check("final forecast is non-negative with no missing value", bool(fc["f"].notna().all() and (fc["f"] >= 0).all()))
        log(f"test rows {len(fc):,}, model total {fc['f'].sum():,.0f} units")

    def int_forecast_test(self, col):
        """Croston, SBA or TSB at origin 2026-10 with the alpha and variant chosen in section 4 (0 for series without history)."""
        meth = col[2:]
        a, seas = self.INT_CHOICE[meth]
        o = mi_of(TEST_ORIGIN)
        v = croston(self.Yh, o, a) if meth in ("croston", "sba") else tsb(self.Yh, o, a)
        if meth == "sba":
            v = v * (1 - a / 2)
        te_sid = self.te_sid
        v = np.where(np.isnan(te_sid), 0.0, v[np.nan_to_num(te_sid).astype(int)])
        return v * (self.te["si_famreg_t"].fillna(1.0).to_numpy() if seas == "seasonal" else 1.0)

    # -- section 10 rules ------------------------------------------------------------
    def adj_eol(self):
        self.adj = Adjustments(self.fc)
        n = int((self.te["after_eol"] == 1).sum())
        self.check("EOL: 156 test rows after EOL_Date", n == 156, n, 156)
        eol = eol_rule(self.adj, self.te["after_eol"].to_numpy())
        self.check("EOL: rows after EOL are 0", bool((self.fc.loc[eol, "f"] == 0).all()))

    def cold_lopo(self):
        cm, fc = self.cm, self.fc
        lc = self.lc = pd.read_csv(self.paths.upstream("reports/eda/launch_curves.csv"))
        cold_base = self.cold_base = pd.read_csv(self.paths.upstream("data/processed/cold_start_base.csv"))
        skm = self.skm = pd.read_parquet(self.paths.upstream("data/processed/sku_master_clean.parquet"),
                                         columns=["SKU_ID", "Replaces_SKU", "Launch_Date", "EOL_Date", "Product_Family"])
        hp = skm[skm["Replaces_SKU"].notna() & (skm["Launch_Date"] <= TEST_ORIGIN)]
        PAIRS = {f"{r.Replaces_SKU}->{r.SKU_ID}": (r.Launch_Date, r.Product_Family) for r in hp.itertuples()}
        self.check("cold start: 6 historical launch pairs match launch_curves.csv",
                   len(PAIRS) == 6 and sorted(PAIRS) == sorted(lc["pair"].unique()), sorted(PAIRS))
        lc["r"] = lc["predecessor_units"] / lc["predecessor_level"]
        fam_m = cm.groupby(["Product_Family", "Date"], observed=True)["y"].sum()
        self.END_DATE = END_DATE = fc["Date"].max()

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

        RAMP = self.RAMP = ramp_from(list(PAIRS))
        self.check("cold start: ramp equals the features stage", bool(np.allclose([RAMP[a] for a, _ in BUCKETS.values()],
                                                                                  cold_base[list(BUCKETS)].iloc[0].to_numpy(), atol=1e-9)))
        rows, ratio_ok = [], True
        for c in cold_base.itertuples():
            a, b = [int(x) for x in c.origin_window_vs_launch.split(" to ")]
            rr_all = [pair_ratios(p, a, b) for p in PAIRS]
            ratio_ok &= bool(abs(np.mean([x[0] for x in rr_all]) - c.hist_pred_ratio) < 1e-6)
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
                    rows.append({"launch": c.successor, "pair": p, "base": k, "months": len(act_s),
                                 "abs_err": np.abs(act_s.to_numpy() - f_).sum(), "actual": act_s.sum(), "forecast": f_.sum()})
        self.check("cold start: predecessor ratios equal the features stage", ratio_ok)
        lopo = self.lopo = pd.DataFrame(rows)
        COLD_LOPO = lopo.groupby("base")[["abs_err", "actual", "forecast"]].sum()
        COLD_LOPO["WAPE"] = COLD_LOPO["abs_err"] / COLD_LOPO["actual"]
        cand = COLD_LOPO.drop("oracle")["WAPE"]
        best_b = cand.idxmin()
        COLD_AUTO = best_b if cand[best_b] < cand["base_taper"] - COLD_MARGIN else "base_taper"
        self.COLD_BASE_USED = self.COLD_BASE or COLD_AUTO
        log(f"cold-start base: {self.COLD_BASE_USED}")

    def adj_cold(self):
        fc, te, cold_base = self.fc, self.te, self.cold_base
        nh = self.nh = (fc["SB_Class_24"] == "no_history").to_numpy()
        cs = fc.loc[nh, SERIES].drop_duplicates()
        counts = cs["SKU_ID"].value_counts().to_dict()
        self.check("cold start: 10 new series", len(cs) == 10 and counts == {"PMP-020": 4, "PTC-029": 3, "THM-012": 3}, counts)
        self.check("cold start: 117 test rows", nh.sum() == cold_base["test_rows"].sum() == 117, int(nh.sum()), 117)
        cb = cold_base.set_index("successor")
        msl = te["months_since_launch"].to_numpy(float)
        share = te["cold_split_share"].to_numpy(float)
        self.check("cold start: cold_split_share sums to 1 per SKU and month", bool(np.allclose(
            pd.Series(share[nh]).groupby([fc.loc[nh, "SKU_ID"].to_numpy(), fc.loc[nh, "Date"].to_numpy()]).sum(), 1.0)))
        base_row = fc["SKU_ID"].map(cb[self.COLD_BASE_USED]).to_numpy(float)
        f_cold = cold_start_forecast(nh, msl, share, base_row, self.RAMP)
        self.adj.adjust("cold start ramp", nh, f_cold, f"ramp x {self.COLD_BASE_USED} x cold_split_share")

    def pred_taper(self):
        fc, te, tr, bt, lc = self.fc, self.te, self.tr, self.bt, self.lc
        tp = self.tp = (te["pred_taper"] == 1).to_numpy()
        self.check("predecessor taper: 54 test rows", tp.sum() == 54, int(tp.sum()), 54)
        rm12 = te["roll_mean_12"].fillna(0).to_numpy(float)
        hist_taper = lc[(lc["months_since_launch"] >= 0) & lc["predecessor_units"].notna()].groupby("pair")["r"].mean()
        TAPER_HIST = float(hist_taper.mean())
        tp_bt = (tr.loc[bt.index, "pred_taper"] == 1).to_numpy() & bt["fold"].isin(BT_LABELS).to_numpy()
        d_tp = self.d_tp = bt[tp_bt].assign(f_rule=lambda d: TAPER_HIST * d["roll_mean_12"].fillna(0))
        w_model, w_rule = wape(d_tp["y"], d_tp["f_final"]), wape(d_tp["y"], d_tp["f_rule"])
        TAPER_AUTO = TAPER_HIST if w_rule < w_model - COLD_MARGIN else None
        self.TAPER_USED = self.PRED_TAPER_FACTOR if self.PRED_TAPER_FACTOR is not None else TAPER_AUTO
        if self.TAPER_USED is not None:
            self.adj.adjust("predecessor taper", tp, self.TAPER_USED * rm12,
                            f"{self.TAPER_USED:.3f} x roll_mean_12 "
                            f"({'run options' if self.PRED_TAPER_FACTOR is not None else 'backtest choice'})")
        else:
            log("predecessor taper: model forecast kept")

    def adj_orion(self):
        fc, te, tr, bt = self.fc, self.te, self.tr, self.bt
        orion_flag = te["orion_na_shutdown"].to_numpy()
        n_te, n_tr = int((orion_flag == 1).sum()), int((tr["orion_na_shutdown"] == 1).sum())
        self.check("Orion: 124 shutdown test rows and none in training", n_te == 124 and n_tr == 0, [n_te, n_tr], [124, 0])
        orion = orion_flag == 1
        self.check("Orion: shutdown rows are Orion Driveline North America",
                   set(fc.loc[orion, "Customer_Name"]) == {"Orion Driveline"} and set(fc.loc[orion, "Region"]) == {"North America"},
                   sorted(set(fc.loc[orion, "Customer_Name"])))
        strike = tr.loc[bt.index, "nexon_strike"].to_numpy() == 1
        s_keys = bt.loc[strike, SERIES].astype(str).drop_duplicates()
        in_s = bt[SERIES].astype(str).merge(s_keys.assign(_s=1), on=SERIES, how="left")["_s"].notna().to_numpy()
        last_m = bt.loc[strike, "Date"].max()
        post = bt["Date"].isin([last_m + pd.DateOffset(months=k) for k in (1, 2)]).to_numpy() & in_s
        cal_folds = [LAB[B] for B in FOLDS if strike[(bt["fold"] == LAB[B]).to_numpy()].any()
                     and not (tr.loc[self.train_mask(B), "nexon_strike"] == 1).any()]
        rows = []
        for fl in cal_folds:
            f_ = (bt["fold"] == fl).to_numpy()
            for part, mk in [("strike months", f_ & strike), ("2 months after", f_ & post), ("other months", f_ & in_s & ~strike & ~post)]:
                rows.append({"fold": fl, "rows": part, "n": int(mk.sum()), "actual": bt.loc[mk, "y"].sum(),
                             "forecast": bt.loc[mk, "f_final"].sum()})
        orion_cal = pd.DataFrame(rows)
        if cal_folds:
            g = orion_cal.groupby("rows")[["actual", "forecast"]].sum()
            ratio = g["actual"] / g["forecast"]
            ORION_CAL = float(np.clip(ratio["strike months"] / ratio["other months"], 0, 1))
        else:
            ORION_CAL = ORION_FALLBACK
        self.ORION_FACTOR_USED = float(self.ORION_FACTOR) if self.ORION_FACTOR is not None else ORION_CAL
        self.orion = orion_rule(self.adj, orion_flag, self.ORION_FACTOR_USED,
                                f"x {self.ORION_FACTOR_USED:.3f} "
                                f"({'run options' if self.ORION_FACTOR is not None else 'Nexon strike calibration'})")

    def adj_dormant(self):
        fc, te = self.fc, self.te
        dm_te = (te["dormant"] == 1).to_numpy()
        n_series = fc.loc[dm_te, SERIES].drop_duplicates().shape[0]
        self.check("dormant: 304 test rows of 16 series", dm_te.sum() == 304 and n_series == 16, [int(dm_te.sum()), n_series], [304, 16])
        if self.ZERO_RULE["dormant"]:
            self.adj.adjust("dormant zero", dm_te, 0.0, "ZERO_RULE['dormant'] from experiment (f)")
        tfo_te = (fc["SB_Class_24"] == "too_few_orders").to_numpy()
        if self.ZERO_RULE["too_few_orders"] and tfo_te.any():
            self.adj.adjust("too_few_orders zero", tfo_te, 0.0, "ZERO_RULE['too_few_orders'] from experiment (f)")

    def adj_backorders(self):
        so = pd.read_csv(self.RAW / "inventory_stockouts.csv", usecols=["Date", "SKU_ID", "Region", "Backordered_Units"])
        bo, bo_tab, in_test = backorder_check(self.adj, so, self.fc, self.te)
        self.check("back-orders: 16 series with 178 units in 2026-10, none added",
                   len(bo) == 16 and int(bo["Backordered_Units"].sum()) == 178, [len(bo), int(bo["Backordered_Units"].sum())], [16, 178])
        self.ADJUSTMENTS = self.adj.rows
        log(f"forecast total: model {self.fc['f_model'].sum():,.0f} -> after the rules {self.fc['f'].sum():,.0f} units")

    # -- quantiles ---------------------------------------------------------------------
    def quantiles(self):
        bt, fc, QCOLS = self.bt, self.fc, self.QCOLS
        lo, _, hi = self.QUANTILE_LEVELS
        fit_labels = BT_LABELS if self.QUANTILE_FIT == "backtest" else BT_LABELS + [HO_LABEL]
        qf = bt.loc[bt["fold"].isin(fit_labels) & (bt["f_final"] > 0), ["y", "f_final", "h_bucket"]].copy()
        _, EDGES = pd.qcut(qf["f_final"], self.QUANTILE_BINS, retbins=True, duplicates="drop")
        EDGES[0], EDGES[-1] = -np.inf, np.inf
        qf["ratio"] = qf["y"] / qf["f_final"]
        qf["sbin"] = pd.cut(qf["f_final"], EDGES, labels=False)
        QR = qf.groupby([qf["h_bucket"].astype(str), "sbin"])["ratio"].quantile([lo, hi]).unstack()
        QR.columns = ["r_lo", "r_hi"]

        def row_ratios(f, h_bucket):
            """Lower and upper ratio of each row's group (horizon bucket x forecast-size bin); 1 where the group is unknown."""
            f = np.asarray(f, float)
            key = pd.MultiIndex.from_arrays([np.asarray(h_bucket).astype(str), pd.cut(f, EDGES, labels=False)])
            r = QR[["r_lo", "r_hi"]].reindex(key).to_numpy()
            r = np.where(np.isnan(r), 1.0, r)
            return r[:, 0].copy(), r[:, 1].copy()

        def pinball(y, p, q):
            d = np.asarray(y, float) - np.asarray(p, float)
            return np.maximum(q * d, (q - 1) * d).sum() / np.asarray(y, float).sum()

        ho_d = bt[bt["fold"] == HO_LABEL]
        p_lo, p_mid, p_hi = quantile_band(ho_d["f_final"], *row_ratios(ho_d["f_final"], ho_d["h_bucket"]))
        cal_rows = []
        for grp, mk in [("all", np.ones(len(ho_d), bool))] + [(h, (ho_d["h_bucket"].astype(str) == h).to_numpy()) for h in H_LABELS]:
            y_ = ho_d["y"].to_numpy(float)[mk]
            cal_rows.append({"h_bucket": grp, "rows": int(mk.sum()), f"share_below_{QCOLS[0]}": (y_ < p_lo[mk]).mean(),
                             f"share_below_{QCOLS[2]}": (y_ < p_hi[mk]).mean(), f"pinball_{QCOLS[0]}": pinball(y_, p_lo[mk], lo),
                             f"pinball_{QCOLS[1]}": pinball(y_, p_mid[mk], 0.5), f"pinball_{QCOLS[2]}": pinball(y_, p_hi[mk], hi)})
        self.QCAL = pd.DataFrame(cal_rows).set_index("h_bucket")
        fc["h_bucket"] = pd.cut(fc["h"], [0, 3, 6, 12, 19], labels=H_LABELS).astype(str)
        f_te = fc["f"].to_numpy(float)
        r_lo, r_hi = row_ratios(f_te, fc["h_bucket"])
        zero_rows = fc["rule"].isin(ZERO_RULES).to_numpy()
        nh, tp, orion = self.nh, self.tp, self.orion
        QWIDEN = self.QWIDEN = {}
        lopo = self.lopo
        lp = lopo[(lopo["base"] == self.COLD_BASE_USED) & (lopo["forecast"] > 0)]
        c_ratio = (lp["actual"] / lp["forecast"]).to_numpy(float)
        c_lo, c_hi = min(float(np.quantile(c_ratio, lo)), 1.0), max(float(np.quantile(c_ratio, hi)), 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            r_lo[nh] = np.exp(-np.sqrt(np.log(np.minimum(r_lo[nh], 1.0)) ** 2 + np.log(c_lo) ** 2))
            r_hi[nh] = np.exp(np.sqrt(np.log(np.maximum(r_hi[nh], 1.0)) ** 2 + np.log(c_hi) ** 2))
        QWIDEN["cold start"] = {"source": f"leave-one-pair-out {self.COLD_BASE_USED}, {len(c_ratio)} SKU totals", "r_lo": c_lo, "r_hi": c_hi}
        d_tp, TAPER_USED = self.d_tp, self.TAPER_USED
        f_tp_bt = (TAPER_USED * d_tp["roll_mean_12"].fillna(0)).to_numpy(float) if TAPER_USED is not None else d_tp["f_final"].to_numpy(float)
        ok = f_tp_bt > 0
        t_ratio = d_tp["y"].to_numpy(float)[ok] / f_tp_bt[ok]
        if len(t_ratio):
            t_lo, t_hi = float(np.quantile(t_ratio, lo)), float(np.quantile(t_ratio, hi))
            r_lo[tp], r_hi[tp] = np.minimum(r_lo[tp], t_lo), np.maximum(r_hi[tp], t_hi)
            QWIDEN["predecessor taper"] = {"source": f"{'taper rule' if TAPER_USED is not None else 'model'} on {len(t_ratio)} backtest run-out rows",
                                           "r_lo": t_lo, "r_hi": t_hi}
        q_lo, q_mid, q_hi = quantile_band(f_te, r_lo, r_hi)
        ow = orion & ~zero_rows
        pre = fc["f_pre_orion"].to_numpy(float)
        _, pre_hi = row_ratios(pre[ow], fc.loc[ow, "h_bucket"])
        q_hi[ow] = np.maximum(q_hi[ow], pre[ow] * np.maximum(pre_hi, r_hi[ow]))
        QWIDEN["Orion NA shutdown"] = {"source": f"upper bound = forecast before the x {self.ORION_FACTOR_USED:.3f} factor x its upper ratio",
                                       "r_lo": None, "r_hi": None}
        fc[QCOLS[0] + "_raw"], fc[QCOLS[2] + "_raw"] = q_lo, q_hi
        self.check("quantiles: P10 <= P50 <= P90 and P10 >= 0 (unrounded)",
                   bool((q_lo <= q_mid + 1e-9).all() and (q_mid <= q_hi + 1e-9).all() and (q_lo >= 0).all()))
        fc["units"] = round_units(fc["f"])
        fc[QCOLS[0]], fc[QCOLS[1]], fc[QCOLS[2]] = round_units(q_lo), fc["units"], round_units(q_hi)
        self.check("quantiles: P10 <= P50 <= P90 and P10 >= 0 (rounded)",
                   bool((fc[QCOLS[0]] <= fc[QCOLS[1]]).all() and (fc[QCOLS[1]] <= fc[QCOLS[2]]).all() and (fc[QCOLS[0]] >= 0).all()))
        zero_rows = fc["rule"].isin(ZERO_RULES)
        self.check("quantiles: zero-rule rows are 0, 0, 0", bool((fc.loc[zero_rows, QCOLS] == 0).all().all()), int(zero_rows.sum()))
        qout = fc[["Date", "SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel"] + QCOLS].copy()
        qout["Date"] = qout["Date"].dt.strftime("%Y-%m")
        qout.to_csv(self.QUANTILES_PATH, index=False, lineterminator="\n")
        log(f"quantiles written: totals {', '.join(f'{c} {qout[c].sum():,}' for c in QCOLS)}")

    # -- hierarchy (file checks) -----------------------------------------------------
    def hierarchy(self):
        fc, skm, P50 = self.fc, self.skm, self.QCOLS[1]
        fam_tot = fc.groupby("Product_Family")["units"].sum()
        reg_tot = fc.groupby("Region")["units"].sum()
        month_tot = fc.groupby(fc["Date"].dt.strftime("%Y-%m"))["units"].sum()
        total = int(fc["units"].sum())
        qback = pd.read_csv(self.QUANTILES_PATH)
        fam_of = skm.drop_duplicates("SKU_ID").set_index("SKU_ID")["Product_Family"].astype(str)
        self.check("hierarchy: quantile file rows, SKUs known, keys unique",
                   len(qback) == len(fc) and bool(qback["SKU_ID"].isin(fam_of.index).all())
                   and not qback.duplicated(["Date", "SKU_ID", "Region"]).any(), len(qback), len(fc))
        f_fam = qback.groupby(qback["SKU_ID"].map(fam_of))[P50].sum()
        f_reg = qback.groupby("Region")[P50].sum()
        f_month = qback.groupby("Date")[P50].sum()
        same = lambda a, b: list(a.sort_index().index) == list(b.sort_index().index) and (a.sort_index().to_numpy() == b.sort_index().to_numpy()).all()
        self.check("hierarchy: file total equals the forecast", int(qback[P50].sum()) == total, int(qback[P50].sum()), total)
        self.check("hierarchy: family totals in the file equal the forecast (family from sku_master_clean)", bool(same(f_fam, fam_tot)))
        self.check("hierarchy: region totals in the file equal the forecast", bool(same(f_reg, reg_tot)))
        self.check("hierarchy: monthly totals in the file equal the forecast", bool(same(f_month, month_tot)))

    # -- submission ---------------------------------------------------------------------
    def submission(self):
        test_keys = pd.read_csv(self.RAW / "test.csv", usecols=["Date", "SKU_ID", "Region"])
        sample = pd.read_csv(self.RAW / "sample_submission.csv")
        sub = build_submission(test_keys, self.fc, self.te["after_eol"].to_numpy(), sample.columns, self.checks)
        self.check("submission: Date is YYYY-MM in sample and submission",
                   bool(sample["Date"].str.fullmatch(r"\d{4}-\d{2}").all() and sub["Date"].str.fullmatch(r"\d{4}-\d{2}").all()))
        sub.to_csv(self.SUBMISSION_PATH, index=False, lineterminator="\n")
        chk = pd.read_csv(self.SUBMISSION_PATH)
        qchk = pd.read_csv(self.QUANTILES_PATH)
        problems = validate_submission(chk, test_keys, sample)
        self.check("submission file read back is valid", not problems, problems, [])
        self.check("quantile file in test.csv order with P50 = submission",
                   bool((qchk[["Date", "SKU_ID", "Region"]].to_numpy() == test_keys.to_numpy()).all()
                        and (qchk[self.QCOLS[1]] == chk["Units_Sold_Forecast"]).all()))
        self.submission_rows = len(chk)
        log(f"submission written: {len(chk):,} rows, total {chk['Units_Sold_Forecast'].sum():,} units")

    # -- save_run ------------------------------------------------------------------------
    def save_run(self):
        bt, fc, QCOLS, GBM_CONFIG = self.bt, self.fc, self.QCOLS, self.GBM_CONFIG
        pd.DataFrame(self.FIT_LOG).to_csv(self.RUN_DIR / "gbm_fits.csv", index=False, lineterminator="\n")
        wt, bs = fold_table(bt, ["f_final_round", "f_snaive"]), fold_table(bt, ["f_final_round"], "bias")
        QCAL = self.QCAL
        self.RUN_METRICS = RUN_METRICS = {
            "WAPE_backtest": float(wt.loc["f_final_round", "pooled_backtest"]), "WAPE_holdout": float(wt.loc["f_final_round", HO_LABEL]),
            "bias_backtest": float(bs.loc["f_final_round", "pooled_backtest"]), "bias_holdout": float(bs.loc["f_final_round", HO_LABEL]),
            "snaive_backtest": float(wt.loc["f_snaive", "pooled_backtest"]),
            f"holdout_below_{QCOLS[0]}": float(QCAL.loc["all", f"share_below_{QCOLS[0]}"]),
            f"holdout_below_{QCOLS[2]}": float(QCAL.loc["all", f"share_below_{QCOLS[2]}"]),
            **{f"units_{c}": int(fc[c].sum()) for c in QCOLS}, "lgb_fits": len(self.FIT_LOG),
            "minutes": round((time.time() - self.T_START) / 60, 1)}
        CHOSEN = {"objective": self.OBJ, "lgb_params": GBM_CONFIG["params"], "rounds": self.ROUNDS, "final_rounds": self.R_FINAL,
                  "features": GBM_CONFIG["features"], "uplift": self.UPLIFT, "trend_chassis_ice": self.TREND,
                  "class_method": self.CLASS_METHOD, "zero_rule": self.ZERO_RULE, "int_choice": self.INT_CHOICE,
                  "cold_base": self.COLD_BASE_USED, "orion_factor": self.ORION_FACTOR_USED, "taper_factor": self.TAPER_USED,
                  "quantile_widening": self.QWIDEN, "final_fit": self.FINAL_FIT}
        finished = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.RUN_DIR / "settings.json", "w", encoding="utf-8", newline="\n") as fh:
            json.dump({"run_id": self.RUN_ID, "status": "finished", "finished": finished, "published": self.PUBLISH,
                       "options": self.OPTIONS, "chosen": CHOSEN, "metrics": RUN_METRICS}, fh, indent=2, default=to_json)
        log_row = {"run_id": self.RUN_ID, "finished": finished, "RUN_EXPERIMENTS": self.RUN_EXPERIMENTS,
                   "lgb_objective": GBM_CONFIG["params"].get("objective"), "rounds": self.ROUNDS, "final_rounds": self.R_FINAL,
                   "EXTRA_PARAMS": json.dumps(self.EXTRA_PARAMS, sort_keys=True, default=to_json),
                   "features": len(GBM_CONFIG["features"]), "cold_base": self.COLD_BASE_USED,
                   "orion_factor": round(self.ORION_FACTOR_USED, 3),
                   "taper_factor": None if self.TAPER_USED is None else round(float(self.TAPER_USED), 3),
                   "quantile_fit": self.QUANTILE_FIT, **RUN_METRICS, "published": self.PUBLISH}
        old_log = pd.read_csv(self.RUN_LOG) if os.path.exists(self.RUN_LOG) else None
        run_log = pd.DataFrame([log_row]) if old_log is None else \
            pd.concat([old_log[old_log["run_id"].astype(str) != self.RUN_ID], pd.DataFrame([log_row])], ignore_index=True)
        run_log.to_csv(self.RUN_LOG, index=False, lineterminator="\n")
        missing = [n for n in self.PUBLISH_TO if not os.path.exists(self.RUN_DIR / n)]
        self.check("run folder holds the six output files", not missing, missing, [])
        if self.PUBLISH:
            for n, dst in self.PUBLISH_TO.items():
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copyfile(self.RUN_DIR / n, dst)
        log(f"run {self.RUN_ID}: WAPE backtest {RUN_METRICS['WAPE_backtest']:.6f}, holdout {RUN_METRICS['WAPE_holdout']:.6f}, "
            f"bias {RUN_METRICS['bias_backtest']:+.6f} / {RUN_METRICS['bias_holdout']:+.6f}, {self.ROUNDS} rounds, "
            f"P50 total {RUN_METRICS['units_P50']:,}" + (" | published" if self.PUBLISH else ""))

    # -- all cells ---------------------------------------------------------------------
    def run(self):
        steps = [self.load, self.harness, self.baselines, self.intermittent, self.gbm_objectives, self.gbm_holdout,
                 self.experiments_defaults, self.exp_trend, self.gbm_final, self.exp_dormant, self.exp_negative, self.exp_class,
                 self.final_candidate, self.bias_drift, self.save_backtest, self.final_fit, self.adj_eol, self.cold_lopo,
                 self.adj_cold, self.pred_taper, self.adj_orion, self.adj_dormant, self.adj_backorders, self.quantiles,
                 self.hierarchy, self.submission, self.save_run]
        for step in steps:
            step()
            if step == self.final_fit:
                # the training table is no longer needed after the final fit except for a few flag columns
                self.tr = self.tr[["Date", "Origin", "w_train", "y", "pred_taper", "nexon_strike", "orion_na_shutdown"]]
                gc.collect()
        return {"run_id": self.RUN_ID, "backtest_rows": int(self.backtest_rows), "test_rows": int(self.submission_rows),
                "lgb_fits": len(self.FIT_LOG), "units_P50": int(self.RUN_METRICS["units_P50"])}


def run(paths, checks=None, mode="full", config=None, run_tag=None):
    """Run the model stage. Returns row counts and the run id."""
    checks = checks or Checks("model")
    cfg = load_config(config)
    options = resolve_options(cfg, mode, run_tag)
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        mr = ModelRun(paths, options, cfg, checks)
        result = mr.run()
    del mr
    gc.collect()
    return result
