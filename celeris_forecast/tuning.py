"""Hyperparameter search helpers for notebooks/06_tuning.ipynb (Optuna TPE search of the r5_level LightGBM model).

Purpose: score LightGBM settings exactly as notebooks/05_modeling.ipynb and celeris_forecast.model score the r5_level
run, so a tuned setting can be compared with r5_level on equal terms. One trial trains the tweedie GBM on the 3
backtest folds (2023-03, 2023-09, 2024-03), picks the round count from a grid with pick_rounds (tolerance 0) on the
raw pooled backtest WAPE, applies the r5_level post-processing (dormant zero rule, rounding to integers) and returns
the pooled backtest WAPE of that final candidate. The best setting then gets one holdout check on 2025-03.

The training mask, feature list, categorical list, scored rows, round selection and post-processing follow
model.ModelRun (load, train_mask, harness, fit_predict, gbm_objectives, final_candidate). model.ModelRun itself is
never instantiated here, because its __init__ writes outputs/runs/<RUN_ID>/settings.json.

Inputs (read only): data/processed/features_train.parquet, reports/features/feature_dictionary.csv and
celeris_forecast/configs/r5_level.json.

Outputs: only files under the output folder given by the caller (the notebook uses outputs/tuning/): the Optuna
study (study.db), the trial table, the holdout comparison and the candidate config JSON.
"""
import copy
import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd

from .config import ROOT
from .model import BACKTEST, BT_LABELS, FOLDS, HOLDOUT, LAB, ROUND_ALIASES, bias, load_config, pick_rounds, wape

EXPECTED_FEATURES = 91
TUNED_KEYS = ["num_leaves", "min_data_in_leaf", "feature_fraction", "bagging_fraction", "lambda_l2", "tweedie_variance_power"]
LEARNING_RATE = 0.03

# Search space: (type, low, high). Every BASELINE value lies inside these bounds.
SPACE = {
    "num_leaves": ("int", 31, 255),
    "min_data_in_leaf": ("int", 50, 500),
    "feature_fraction": ("float", 0.6, 0.9),
    "bagging_fraction": ("float", 0.6, 0.9),
    "lambda_l2": ("float", 0.0, 10.0),
    "tweedie_variance_power": ("float", 1.2, 1.7),
}


def baseline_values(cfg):
    """The tuned keys at their r5_level values: five from lgb_base_params, tweedie_variance_power from EXTRA_PARAMS."""
    base = cfg["lgb_base_params"]
    out = {k: base[k] for k in TUNED_KEYS if k != "tweedie_variance_power"}
    out["tweedie_variance_power"] = cfg["options"]["EXTRA_PARAMS"]["tweedie_variance_power"]
    return out


BASELINE = baseline_values(load_config())

# Reported r5_level numbers (source: outputs/runs/run_log.csv, row r5_level; f_final_round of the r5_level run).
R5_REFERENCE = {"WAPE_backtest": 0.289286304211873, "WAPE_holdout": 0.28756063508507146,
                "bias_backtest": -0.06259884384461058, "bias_holdout": 0.05178894897201297, "rounds": 800}


# ---------------------------------------------------------------------------
# data
@dataclass
class TuningData:
    """The training table and the fold bookkeeping of ModelRun.load and ModelRun.harness."""
    tr: pd.DataFrame
    FEATURES: list
    CATEG: list
    SCORE_IDX: dict
    Y: dict
    DORMANT: dict
    TRAIN_IDX: dict


def prepare_data(tr, fdict):
    """Feature list, categorical list, scored rows and training rows exactly as ModelRun.load and ModelRun.harness.

    FEATURES: dictionary columns whose group is not key or target, plus h and Region, minus year.
    CATEG: columns of that list (before removing year) with category dtype.
    Scored rows: Origin in FOLDS, w_train == 1 and y not missing; SCORE_IDX[B] are those with Origin == B.
    Training rows of fold B: Date <= B, w_train == 1 and y not missing.
    """
    features_all = [c for c, g in zip(fdict["column"], fdict["group"]) if g not in ("key", "target")] + ["h", "Region"]
    features = [c for c in features_all if c != "year"]
    categ = [c for c in features_all if str(tr[c].dtype) == "category"]
    if len(features) != EXPECTED_FEATURES:
        print(f"warning: {len(features)} model features, r5_level used {EXPECTED_FEATURES}")
    scored = tr["Origin"].isin(FOLDS) & (tr["w_train"] == 1) & tr["y"].notna()
    score_idx, y, dormant, train_idx = {}, {}, {}, {}
    for B in FOLDS:
        idx = tr.index[scored & (tr["Origin"] == B)]
        score_idx[B] = idx
        y[B] = tr.loc[idx, "y"].to_numpy(np.float64)
        dormant[B] = (tr.loc[idx, "dormant"] == 1).to_numpy()
        t_idx = tr.index[(tr["Date"] <= B) & (tr["w_train"] == 1) & tr["y"].notna()]
        if len(t_idx) and not tr.loc[t_idx, "Date"].max() <= B:
            raise ValueError(f"fold {LAB[B]}: a training row has Date after the fold origin")
        train_idx[B] = t_idx
    return TuningData(tr, features, categ, score_idx, y, dormant, train_idx)


def load_data(root=ROOT):
    """Read features_train.parquet and feature_dictionary.csv under root and return TuningData."""
    root = Path(root)
    train_path = root / "data" / "processed" / "features_train.parquet"
    dict_path = root / "reports" / "features" / "feature_dictionary.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"{train_path} is missing: run `npm run pipeline` or notebooks 02 to 04 first")
    fdict = pd.read_csv(dict_path)
    wanted = [c for c, g in zip(fdict["column"], fdict["group"]) if g not in ("key", "target")] + ["h", "Region"]
    cols = list(dict.fromkeys(["Origin", "Date", "w_train", "y", "dormant"] + wanted))
    tr = pd.read_parquet(train_path, columns=cols)
    return prepare_data(tr, fdict)


# ---------------------------------------------------------------------------
# parameters
def lgb_params(base_cfg, trial_values):
    """LightGBM parameters of one trial: lgb_base_params, the tweedie objective, EXTRA_PARAMS, then the tuned values.

    learning_rate stays 0.03 (EXTRA_PARAMS); num_threads, seed, deterministic, force_col_wise, max_bin and
    bagging_freq stay from the config. Only the keys of SPACE may be tuned; round counts are never set here.
    """
    bad = set(trial_values) & ROUND_ALIASES
    if bad:
        raise ValueError(f"round counts are set with the round grid, not as parameters: {sorted(bad)}")
    unknown = set(trial_values) - set(SPACE)
    if unknown:
        raise ValueError(f"only {TUNED_KEYS} can be tuned, got {sorted(unknown)}")
    params = {**base_cfg["lgb_base_params"], **base_cfg["objectives"]["tweedie"], **base_cfg["options"]["EXTRA_PARAMS"],
              **trial_values}
    if params["learning_rate"] != LEARNING_RATE:
        raise ValueError(f"learning_rate must be {LEARNING_RATE}, got {params['learning_rate']}")
    return params


def suggest(trial, space=SPACE):
    """Values of the tuned keys for one Optuna trial."""
    out = {}
    for k, (kind, lo, hi) in space.items():
        out[k] = trial.suggest_int(k, lo, hi) if kind == "int" else trial.suggest_float(k, lo, hi)
    return out


# ---------------------------------------------------------------------------
# fitting and scoring
def fit_fold(data, B, params, grid):
    """Train on the rows of fold B (Date <= B) and predict its scored rows after each round count in grid.

    Same as ModelRun.fit_predict for the tweedie objective: predictions clipped at 0, float32.
    Returns ({rounds: predictions}, seconds).
    """
    t = time.time()
    grid = sorted({int(k) for k in grid})
    tr, idx = data.tr, data.TRAIN_IDX[B]
    ds = lgb.Dataset(tr.loc[idx, data.FEATURES], tr.loc[idx, "y"].to_numpy(np.float64),
                     categorical_feature=[c for c in data.FEATURES if c in data.CATEG])
    booster = lgb.train(params, ds, max(grid))
    del ds
    Xs = tr.loc[data.SCORE_IDX[B], data.FEATURES]
    out = {k: np.clip(booster.predict(Xs, num_iteration=k), 0, None).astype(np.float32) for k in grid}
    del booster, Xs
    gc.collect()
    return out, time.time() - t


def final_candidate(pred, dormant_mask):
    """The r5_level final candidate from GBM predictions: dormant rows set to 0, then rounded to integers.

    These post-processing decisions are taken from the r5_level run (outputs/runs/r5_level/experiments.csv) and kept
    fixed: dormant zero rule on, too_few_orders rows kept as the model forecast, intermittent and lumpy rows kept as the
    GBM, no Chassis & Structural ICE trend. Mirrors ModelRun.final_candidate and its f_final_round column.
    """
    f = np.where(np.asarray(dormant_mask, bool), 0.0, np.asarray(pred, float)).astype(np.float32)
    return np.round(f).astype(np.float32)


def score_trial(data, params, grid, report=None):
    """Pooled backtest WAPE of the r5_level final candidate for one parameter set.

    Folds run in BACKTEST order (2023-03 first). After each fold except the last one (steps 0 and 1),
    report(step, value) is called (if given) with the raw pooled WAPE of the folds done so far at their best round
    count; the notebook uses it for Optuna pruning. There is no report after the last fold, because pruning a trial
    whose three folds are already trained would throw away a finished result and save no time.
    After the 3 folds the round count is pick_rounds(table, 0.0) on the raw pooled WAPE (as 05_modeling with
    ROUNDS_TOL 0, no early stopping) and the returned value is the pooled WAPE of the rounded final candidate.

    Parity check: with the r5_level parameters and grid [300, 500, 800, 1200, 1600] the value is 0.289286 (the
    r5_level f_final_round pooled backtest WAPE) as long as 800 stays the best round count.
    """
    grid = sorted({int(k) for k in grid})
    preds, seconds = {}, {}
    for i, B in enumerate(BACKTEST):
        preds[B], seconds[LAB[B]] = fit_fold(data, B, params, grid)
        if report is not None and i < len(BACKTEST) - 1:
            done = BACKTEST[:i + 1]
            yd = np.concatenate([data.Y[b] for b in done])
            report(i, min(wape(yd, np.concatenate([preds[b][k] for b in done])) for k in grid))
    yb = np.concatenate([data.Y[B] for B in BACKTEST])
    rows = []
    for k in grid:
        fb = np.concatenate([preds[B][k] for B in BACKTEST])
        r = {"rounds": k, "WAPE_pooled_backtest": wape(yb, fb), "bias_pooled_backtest": bias(yb, fb)}
        r.update({LAB[B]: wape(data.Y[B], preds[B][k]) for B in BACKTEST})
        rows.append(r)
    table = pd.DataFrame(rows)
    rounds = pick_rounds(table, 0.0)
    final = {B: final_candidate(preds[B][rounds], data.DORMANT[B]) for B in BACKTEST}
    fb = np.concatenate([final[B] for B in BACKTEST])
    raw = table.loc[table["rounds"] == rounds].iloc[0]
    return {"value": float(wape(yb, fb)), "rounds": rounds, "bias_backtest": float(bias(yb, fb)),
            "WAPE_raw_backtest": float(raw["WAPE_pooled_backtest"]),
            "WAPE_fold": {LAB[B]: float(wape(data.Y[B], final[B])) for B in BACKTEST},
            "seconds": {k: round(v, 1) for k, v in seconds.items()}, "table": table}


def trial_attrs(result):
    """Flat JSON-safe summary of score_trial's result, stored with trial.set_user_attr."""
    out = {"rounds": int(result["rounds"]), "WAPE_raw_backtest": result["WAPE_raw_backtest"],
           "bias_backtest": result["bias_backtest"]}
    out.update({f"WAPE_{k}": v for k, v in result["WAPE_fold"].items()})
    out.update({f"seconds_{k}": v for k, v in result["seconds"].items()})
    return out


def holdout_check(data, params, rounds):
    """Fit on the 2025-03 holdout fold with the chosen round count and score the final candidate on its rows."""
    out, sec = fit_fold(data, HOLDOUT, params, [rounds])
    f = final_candidate(out[int(rounds)], data.DORMANT[HOLDOUT])
    y = data.Y[HOLDOUT]
    return {"WAPE_holdout": float(wape(y, f)), "bias_holdout": float(bias(y, f)), "rounds": int(rounds),
            "seconds": round(sec, 1)}


def adopt(best, reference=R5_REFERENCE, margin=0.001):
    """True only if the best trial beats r5_level by more than margin on both the backtest and the holdout WAPE."""
    bt_ok = best["WAPE_backtest"] < reference["WAPE_backtest"] - margin
    ho_ok = best["WAPE_holdout"] < reference["WAPE_holdout"] - margin
    reason = (f"backtest WAPE {best['WAPE_backtest']:.6f} vs r5_level {reference['WAPE_backtest']:.6f} "
              f"({'better' if bt_ok else 'not better'} by more than {margin}), holdout WAPE {best['WAPE_holdout']:.6f} vs "
              f"r5_level {reference['WAPE_holdout']:.6f} ({'better' if ho_ok else 'not better'} by more than {margin})")
    return bool(bt_ok and ho_ok), reason


def write_candidate_config(path, values, rounds, cfg):
    """Write a model config in the r5_level.json format with the tuned values and the chosen round count."""
    out = copy.deepcopy(cfg)
    out["description"] = ("Tuning candidate from notebooks/06_tuning.ipynb (Optuna search of the r5_level LightGBM "
                          "settings). Not adopted automatically: run the pipeline with this config only if you decide to.")
    opts = out["options"]
    opts["ROUND_GRID"] = [int(rounds)]
    opts["DEFAULT_ROUNDS"] = None
    opts["RUN_TAG"] = "tuned_candidate"
    opts["PUBLISH"] = False
    opts["EXTRA_PARAMS"] = {"learning_rate": LEARNING_RATE, "tweedie_variance_power": float(values["tweedie_variance_power"])}
    for k in TUNED_KEYS:
        if k != "tweedie_variance_power":
            out["lgb_base_params"][k] = int(values[k]) if SPACE[k][0] == "int" else float(values[k])
    out = {k: out[k] for k in ["description", "options", "fast", "lgb_base_params", "objectives"] if k in out}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    return path


# ---------------------------------------------------------------------------
# Optuna study helpers
def open_study(out_dir, study_name, seed, n_startup, prune_percentile):
    """Create or reopen the study stored in out_dir/study.db (TPE sampler, percentile pruner).

    The sampler seed is seed plus the number of trials already stored. A new study uses seed itself; a resumed study
    gets a different but still reproducible seed, so it does not repeat the suggestions of the previous session (a
    sampler reseeded with the same seed would draw the same random startup values again).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=study_name, storage=f"sqlite:///{(out_dir / 'study.db').as_posix()}", direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.PercentilePruner(percentile=prune_percentile, n_startup_trials=n_startup, n_warmup_steps=0),
        load_if_exists=True)
    n_stored = len(study.get_trials(deepcopy=False))
    if n_stored:
        study.sampler = optuna.samplers.TPESampler(seed=seed + n_stored)
    return study


def mark_stale_running(study):
    """Set trials left RUNNING (by a killed kernel) to FAIL so they do not count as finished. Returns their numbers.

    Only call this when no other process is running trials of the same study.
    """
    stale = [t for t in study.get_trials(deepcopy=False) if t.state == optuna.trial.TrialState.RUNNING]
    for t in stale:
        study._storage.set_trial_state_values(t._trial_id, optuna.trial.TrialState.FAIL)
    return [t.number for t in stale]


def _is_baseline(params):
    return set(params) == set(BASELINE) and all(np.isclose(float(params[k]), float(v)) for k, v in BASELINE.items())


def enqueue_baseline(study):
    """Enqueue the r5_level values unless a finished or waiting trial already has them. Returns True if enqueued."""
    S = optuna.trial.TrialState
    for t in study.get_trials(deepcopy=False):
        if t.state in (S.COMPLETE, S.PRUNED) and _is_baseline(t.params):
            return False
        if t.state == S.WAITING and _is_baseline(t.system_attrs.get("fixed_params", {})):
            return False
    study.enqueue_trial(dict(BASELINE))
    return True


def finished_count(study):
    """Number of COMPLETE plus PRUNED trials."""
    S = optuna.trial.TrialState
    return sum(t.state in (S.COMPLETE, S.PRUNED) for t in study.get_trials(deepcopy=False))


def make_objective(data, cfg, grid):
    """Optuna objective: suggest values, score_trial with pruning after folds 1 and 2, results stored as user attrs."""
    def objective(trial):
        values = suggest(trial)
        params = lgb_params(cfg, values)

        def report(step, value):
            trial.report(value, step)
            if trial.should_prune():
                trial.set_user_attr("pruned_after", BT_LABELS[step])
                trial.set_user_attr("WAPE_raw_partial", float(value))
                raise optuna.TrialPruned()

        res = score_trial(data, params, grid, report)
        for k, v in trial_attrs(res).items():
            trial.set_user_attr(k, v)
        return res["value"]
    return objective


TRIAL_ATTR_COLUMNS = (["rounds", "WAPE_raw_backtest", "bias_backtest"] + [f"WAPE_{b}" for b in BT_LABELS]
                      + [f"seconds_{b}" for b in BT_LABELS] + ["pruned_after", "WAPE_raw_partial"])


def trials_frame(study):
    """One row per trial: number, state, value, the tuned values and the stored results."""
    rows = []
    for t in study.get_trials(deepcopy=False):
        r = {"number": t.number, "state": t.state.name, "value": t.value}
        r.update({k: t.params.get(k) for k in TUNED_KEYS})
        r.update({k: t.user_attrs.get(k) for k in TRIAL_ATTR_COLUMNS})
        rows.append(r)
    return pd.DataFrame(rows, columns=["number", "state", "value"] + TUNED_KEYS + TRIAL_ATTR_COLUMNS)


def save_trials_csv(study, path):
    """Write trials_frame(study) to path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    trials_frame(study).to_csv(path, index=False, lineterminator="\n")
    return path
