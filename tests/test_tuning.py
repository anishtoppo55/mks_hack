"""Fast unit tests of celeris_forecast.tuning (synthetic data only, no real data and no real search)."""
import json

import numpy as np
import optuna
import pandas as pd
import pytest

from celeris_forecast import model, tuning

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ---------------------------------------------------------------------------
# synthetic data with the column names the tuning code reads
def synthetic_data():
    rng = np.random.default_rng(0)
    origins = pd.date_range("2022-01-01", "2025-03-01", freq="MS")
    rows = []
    for s in range(30):
        level = 2.0 + s % 7
        for o in origins:
            for h in (1, 2, 3):
                rows.append({"Origin": o, "Date": o + pd.DateOffset(months=h), "h": h, "Region": f"R{s % 3}",
                             "fam": f"F{s % 2}", "x1": level, "x2": rng.normal(), "year": (o + pd.DateOffset(months=h)).year,
                             "dormant": int(s == 0)})
    tr = pd.DataFrame(rows)
    tr["y"] = rng.poisson(1.5 * tr["x1"] + tr["h"]).astype(np.float32)
    tr.loc[tr.index % 97 == 5, "y"] = np.nan
    tr["w_train"] = np.where(tr.index % 41 == 3, 0, 1)
    tr["Region"] = tr["Region"].astype("category")
    tr["fam"] = tr["fam"].astype("category")
    fdict = pd.DataFrame({"column": ["Origin", "Date", "Region", "h", "y", "w_train", "x1", "x2", "fam", "dormant", "year"],
                          "group": ["key", "key", "key", "key", "target", "target", "history", "history", "static",
                                    "intermittency", "calendar"]})
    return tuning.prepare_data(tr, fdict)


SMALL = {"num_leaves": 7, "min_data_in_leaf": 5, "feature_fraction": 0.9, "bagging_fraction": 0.9, "lambda_l2": 1.0,
         "tweedie_variance_power": 1.5}


def test_prepare_data_matches_model_run_rules():
    d = synthetic_data()
    assert d.FEATURES == ["x1", "x2", "fam", "dormant", "h", "Region"]  # no key/target columns, no year
    assert set(d.CATEG) == {"Region", "fam"}
    tr = d.tr
    for B in model.FOLDS:
        sc = tr.loc[d.SCORE_IDX[B]]
        assert (sc["Origin"] == B).all() and (sc["w_train"] == 1).all() and sc["y"].notna().all()
        exp = tr.index[(tr["Origin"] == B) & (tr["w_train"] == 1) & tr["y"].notna()]
        assert d.SCORE_IDX[B].equals(exp)
        t = tr.loc[d.TRAIN_IDX[B]]
        assert t["Date"].max() <= B and (t["w_train"] == 1).all() and t["y"].notna().all()
        assert len(t) == int(((tr["Date"] <= B) & (tr["w_train"] == 1) & tr["y"].notna()).sum())
        assert np.array_equal(d.DORMANT[B], (sc["dormant"] == 1).to_numpy())


def test_load_data_missing_file_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="npm run pipeline"):
        tuning.load_data(tmp_path)


# ---------------------------------------------------------------------------
def test_score_trial_matches_hand_computation():
    d = synthetic_data()
    cfg = model.load_config()
    params = tuning.lgb_params(cfg, SMALL)
    reports = []
    res = tuning.score_trial(d, params, [6, 3], report=lambda s, v: reports.append((s, v)))
    assert [s for s, _ in reports] == [0, 1]  # no report after the last fold

    preds = {B: tuning.fit_fold(d, B, params, [3, 6])[0] for B in model.BACKTEST}
    yb = np.concatenate([d.Y[B] for B in model.BACKTEST])
    tab = pd.DataFrame([{"rounds": k, "WAPE_pooled_backtest": model.wape(yb, np.concatenate([preds[B][k] for B in model.BACKTEST]))}
                        for k in (3, 6)])
    k = model.pick_rounds(tab, 0.0)
    assert res["rounds"] == k
    fin = np.concatenate([np.round(np.where(d.DORMANT[B], 0, preds[B][k])) for B in model.BACKTEST])
    assert res["value"] == pytest.approx(model.wape(yb, fin), rel=1e-12)
    assert res["bias_backtest"] == pytest.approx(model.bias(yb, fin), rel=1e-12)
    assert res["WAPE_raw_backtest"] == pytest.approx(tab.loc[tab["rounds"] == k, "WAPE_pooled_backtest"].iloc[0])
    # first report: raw WAPE of fold 2023-03 at its best round count
    B0 = model.BACKTEST[0]
    assert reports[0][1] == pytest.approx(min(model.wape(d.Y[B0], preds[B0][r]) for r in (3, 6)))
    assert set(res["WAPE_fold"]) == set(model.BT_LABELS)
    attrs = tuning.trial_attrs(res)
    json.dumps(attrs)
    assert attrs["rounds"] == k and "seconds_2024-03" in attrs

    ho = tuning.holdout_check(d, params, k)
    ph = tuning.fit_fold(d, model.HOLDOUT, params, [k])[0][k]
    fh = np.round(np.where(d.DORMANT[model.HOLDOUT], 0, ph))
    assert ho["WAPE_holdout"] == pytest.approx(model.wape(d.Y[model.HOLDOUT], fh), rel=1e-12)


def test_make_objective_stores_results_and_prunes_after_first_fold():
    d = synthetic_data()
    cfg = model.load_config()
    st = optuna.create_study(direction="minimize")
    st.enqueue_trial({**SMALL, "min_data_in_leaf": 50, "num_leaves": 31})
    st.optimize(tuning.make_objective(d, cfg, [3, 6]), n_trials=1)
    t = st.trials[0]
    assert t.state == optuna.trial.TrialState.COMPLETE and t.user_attrs["rounds"] in (3, 6)
    assert t.value == pytest.approx(t.user_attrs["WAPE_raw_backtest"], abs=0.2)
    pr = optuna.create_study(direction="minimize", pruner=optuna.pruners.ThresholdPruner(upper=0.0))
    pr.optimize(tuning.make_objective(d, cfg, [3]), n_trials=1)
    p = pr.trials[0]
    assert p.state == optuna.trial.TrialState.PRUNED and p.user_attrs["pruned_after"] == "2023-03"


class PruneAtStep(optuna.pruners.BasePruner):
    """Prunes as soon as a value is reported at the given step."""

    def __init__(self, step):
        self.step = step

    def prune(self, study, trial):
        return trial.last_step == self.step


def test_make_objective_never_prunes_after_the_last_fold():
    d = synthetic_data()
    cfg = model.load_config()
    st = optuna.create_study(direction="minimize", pruner=PruneAtStep(len(model.BACKTEST) - 1))
    st.optimize(tuning.make_objective(d, cfg, [3]), n_trials=1)
    t = st.trials[0]
    assert t.state == optuna.trial.TrialState.COMPLETE and "pruned_after" not in t.user_attrs
    assert sorted(t.intermediate_values) == [0, 1]
    st2 = optuna.create_study(direction="minimize", pruner=PruneAtStep(1))
    st2.optimize(tuning.make_objective(d, cfg, [3]), n_trials=1)
    assert st2.trials[0].state == optuna.trial.TrialState.PRUNED and st2.trials[0].user_attrs["pruned_after"] == "2023-09"


def test_final_candidate_zeroes_dormant_and_rounds():
    out = tuning.final_candidate(np.array([1.4, 2.6, 7.7, 0.2], np.float32), np.array([False, False, True, False]))
    assert out.dtype == np.float32
    assert out.tolist() == [1.0, 3.0, 0.0, 0.0]


def test_lgb_params_keeps_fixed_keys_and_rejects_round_alias():
    cfg = model.load_config()
    p = tuning.lgb_params(cfg, {"num_leaves": 100, "min_data_in_leaf": 300, "feature_fraction": 0.7,
                                "bagging_fraction": 0.65, "lambda_l2": 4.0, "tweedie_variance_power": 1.25})
    assert p["learning_rate"] == 0.03 and p["num_threads"] == 8 and p["seed"] == 0
    assert p["deterministic"] is True and p["max_bin"] == 127 and p["bagging_freq"] == 1 and p["objective"] == "tweedie"
    assert (p["num_leaves"], p["min_data_in_leaf"], p["feature_fraction"], p["bagging_fraction"], p["lambda_l2"],
            p["tweedie_variance_power"]) == (100, 300, 0.7, 0.65, 4.0, 1.25)
    assert tuning.lgb_params(cfg, {})["tweedie_variance_power"] == 1.5  # EXTRA_PARAMS wins over the objective's 1.3
    with pytest.raises(ValueError, match="round"):
        tuning.lgb_params(cfg, {"num_iterations": 10})
    with pytest.raises(ValueError):
        tuning.lgb_params(cfg, {"learning_rate": 0.1})


def test_baseline_is_r5_level_and_inside_space():
    cfg = json.loads((model.DEFAULT_CONFIG).read_text(encoding="utf-8"))
    b = cfg["lgb_base_params"]
    assert tuning.BASELINE == {"num_leaves": b["num_leaves"], "min_data_in_leaf": b["min_data_in_leaf"],
                               "feature_fraction": b["feature_fraction"], "bagging_fraction": b["bagging_fraction"],
                               "lambda_l2": b["lambda_l2"],
                               "tweedie_variance_power": cfg["options"]["EXTRA_PARAMS"]["tweedie_variance_power"]}
    assert tuning.BASELINE == {"num_leaves": 63, "min_data_in_leaf": 200, "feature_fraction": 0.8, "bagging_fraction": 0.8,
                               "lambda_l2": 1.0, "tweedie_variance_power": 1.5}
    assert set(tuning.SPACE) == set(tuning.BASELINE)
    for k, (_, lo, hi) in tuning.SPACE.items():
        assert lo <= tuning.BASELINE[k] <= hi


def test_adopt_needs_both_wapes_beyond_margin():
    ref = tuning.R5_REFERENCE
    bt, ho = ref["WAPE_backtest"], ref["WAPE_holdout"]
    assert tuning.adopt({"WAPE_backtest": bt - 0.002, "WAPE_holdout": ho - 0.002})[0] is True
    assert tuning.adopt({"WAPE_backtest": bt - 0.002, "WAPE_holdout": ho})[0] is False
    assert tuning.adopt({"WAPE_backtest": bt, "WAPE_holdout": ho - 0.002})[0] is False
    assert tuning.adopt({"WAPE_backtest": bt - 0.001, "WAPE_holdout": ho - 0.002})[0] is False  # exact margin is not enough
    assert tuning.adopt({"WAPE_backtest": bt - 0.002, "WAPE_holdout": ho - 0.001})[0] is False
    ok, reason = tuning.adopt({"WAPE_backtest": bt - 0.002, "WAPE_holdout": ho - 0.002})
    assert isinstance(reason, str) and "\n" not in reason


def test_write_candidate_config_loads(tmp_path):
    cfg = model.load_config()
    vals = {"num_leaves": 127, "min_data_in_leaf": 120, "feature_fraction": 0.71, "bagging_fraction": 0.66,
            "lambda_l2": 3.3, "tweedie_variance_power": 1.42}
    path = tuning.write_candidate_config(tmp_path / "sub" / "tuned.json", vals, 1200, cfg)
    assert b"\r\n" not in path.read_bytes()
    c = model.load_config(path)
    o = model.resolve_options(c, "full")
    assert o["ROUND_GRID"] == [1200] and o["DEFAULT_ROUNDS"] is None and o["RUN_TAG"] == "tuned_candidate"
    assert o["PUBLISH"] is False and o["EXTRA_PARAMS"] == {"learning_rate": 0.03, "tweedie_variance_power": 1.42}
    assert c["lgb_base_params"]["num_leaves"] == 127 and c["lgb_base_params"]["lambda_l2"] == 3.3
    assert c["lgb_base_params"]["num_threads"] == 8 and c["objectives"] == cfg["objectives"] and c["fast"] == cfg["fast"]
    assert model.resolve_options(c, "fast")["ROUND_GRID"] == [10, 20]
    assert "tuning candidate" in c["description"].lower()
    assert cfg["options"]["RUN_TAG"] == "r5_level"  # the input config is not modified


def test_study_is_resumable(tmp_path):
    S = optuna.trial.TrialState

    def fake(trial):
        v = tuning.suggest(trial)
        trial.set_user_attr("rounds", 800)
        return v["lambda_l2"]

    st = tuning.open_study(tmp_path, "t", seed=0, n_startup=5, prune_percentile=50)
    assert (tmp_path / "study.db").exists()
    assert tuning.enqueue_baseline(st) is True
    assert tuning.enqueue_baseline(st) is False  # already waiting
    st.optimize(fake, n_trials=1)
    assert tuning.finished_count(st) == 1
    assert st.trials[0].params == tuning.BASELINE

    st2 = tuning.open_study(tmp_path, "t", seed=0, n_startup=5, prune_percentile=50)
    assert tuning.finished_count(st2) == 1
    assert tuning.enqueue_baseline(st2) is False  # baseline already complete
    assert not [t for t in st2.trials if t.state == S.WAITING]

    st2.ask()  # left RUNNING, as by a killed kernel
    assert [t.state for t in st2.trials].count(S.RUNNING) == 1
    assert tuning.mark_stale_running(st2) == [1]
    st3 = tuning.open_study(tmp_path, "t", seed=0, n_startup=5, prune_percentile=50)
    assert [t.state for t in st3.trials] == [S.COMPLETE, S.FAIL]
    assert tuning.finished_count(st3) == 1

    df = tuning.trials_frame(st3)
    assert list(df["state"]) == ["COMPLETE", "FAIL"] and df.loc[0, "rounds"] == 800 and df.loc[0, "num_leaves"] == 63
    p = tuning.save_trials_csv(st3, tmp_path / "trials.csv")
    assert b"\r\n" not in p.read_bytes() and len(pd.read_csv(p)) == 2


def test_resumed_study_does_not_repeat_suggestions(tmp_path):
    def fake(trial):
        return tuning.suggest(trial)["lambda_l2"]

    st = tuning.open_study(tmp_path, "t", seed=0, n_startup=5, prune_percentile=50)
    tuning.enqueue_baseline(st)
    st.optimize(fake, n_trials=2)  # trial 0 baseline, trial 1 first random suggestion
    st2 = tuning.open_study(tmp_path, "t", seed=0, n_startup=5, prune_percentile=50)
    st2.optimize(fake, n_trials=1)
    trials = st2.trials
    assert len(trials) == 3 and trials[2].params != trials[1].params
    fresh = tuning.open_study(tmp_path / "fresh", "t", seed=0, n_startup=5, prune_percentile=50)
    tuning.enqueue_baseline(fresh)
    fresh.optimize(fake, n_trials=2)
    assert fresh.trials[1].params == trials[1].params  # a new study with the same seed is reproducible
