"""Fast unit tests of the model stage helpers, the manifest and the submission checks (synthetic data only)."""
import json

import numpy as np
import pandas as pd
import pytest

from celeris_forecast import cli, manifest, model, quality
from celeris_forecast.config import ROOT, Paths
from celeris_forecast.quality import CheckFailed, Checks


# ---------------------------------------------------------------------------
# metrics and rounds selection
def test_wape_and_bias():
    a, f = [10, 0, 30], [12, 3, 24]
    assert model.wape(a, f) == pytest.approx((2 + 3 + 6) / 40)
    assert model.bias(a, f) == pytest.approx((39 - 40) / 40)
    assert model.bias([10, 10], [15, 15]) == pytest.approx(0.5)  # positive = over-forecast


def test_metrics_and_fold_table():
    df = pd.DataFrame({"y": [10.0, 20.0, 5.0, 5.0, 8.0, 2.0],
                       "f": [12.0, 18.0, 5.0, 7.0, 8.0, 4.0],
                       "fold": ["2023-03", "2023-03", "2023-09", "2024-03", "2025-03", "2025-03"],
                       "grp": ["a", "b", "a", "b", "a", "b"]})
    m = model.metrics(df, "f", "grp")
    assert m.loc["a", "WAPE"] == pytest.approx(2 / 23) and m.loc["b", "rows"] == 3
    assert model.metrics(df, "f").loc["all", "actual"] == 50
    t = model.fold_table(df, ["f"])
    assert t.loc["f", "2023-03"] == pytest.approx(4 / 30)
    assert t.loc["f", "pooled_backtest"] == pytest.approx(6 / 40)  # 3 backtest folds only
    assert t.loc["f", "pooled_all"] == pytest.approx(8 / 50)
    assert model.fold_table(df, ["f"], "bias").loc["f", "2025-03"] == pytest.approx(0.2)


def test_pick_rounds_smallest_within_tolerance():
    g = pd.DataFrame({"rounds": [300, 500, 800, 1200], "WAPE_pooled_backtest": [0.30, 0.2903, 0.2900, 0.2901]})
    assert model.pick_rounds(g, 0.0) == 800
    assert model.pick_rounds(g, 0.0002) == 800
    assert model.pick_rounds(g, 0.0005) == 500
    assert model.pick_rounds(g, 0.05) == 300


def test_croston_sba_tsb_on_a_simple_series():
    Y = np.array([[4.0, 0.0, 4.0, 0.0, np.nan, 4.0]])
    # first order: size 4, interval 1; second order after 2 months: interval 1 + 0.2 x (2 - 1) = 1.2
    assert model.croston(Y, 3, 0.2)[0] == pytest.approx(4 / 1.2)
    assert model.tsb(np.array([[0.0, 0.0]]), 1, 0.1)[0] == 0.0
    assert model.croston(np.array([[np.nan, 0.0]]), 1, 0.1)[0] == 0.0


# ---------------------------------------------------------------------------
# configuration
def test_default_config_is_r5_level():
    cfg = model.load_config()
    opts = model.resolve_options(cfg, "full")
    assert opts["RUN_EXPERIMENTS"] is False and opts["DEFAULT_OBJ"] == "tweedie" and opts["DEFAULT_ROUNDS"] is None
    assert opts["ROUND_GRID"] == [300, 500, 800, 1200] and opts["RUN_TAG"] == "r5_level"
    assert opts["EXTRA_PARAMS"] == {"learning_rate": 0.03, "tweedie_variance_power": 1.5}
    assert list(opts) == model.OPTION_KEYS
    settings = ROOT / "outputs" / "runs" / "r5_level" / "settings.json"
    if settings.exists():
        st = json.loads(settings.read_text(encoding="utf-8"))
        assert opts == st["options"]
        params = {**cfg["lgb_base_params"], **cfg["objectives"]["tweedie"], **opts["EXTRA_PARAMS"]}
        assert params == st["chosen"]["lgb_params"]


def test_fast_mode_options():
    cfg = model.load_config()
    fast = model.resolve_options(cfg, "fast")
    assert fast["ROUND_GRID"] == [10, 20] and fast["DEFAULT_ROUNDS"] is None and fast["RUN_TAG"] == "r5_level_fast"
    cfg["options"]["DEFAULT_ROUNDS"] = 800
    assert model.resolve_options(cfg, "fast")["DEFAULT_ROUNDS"] == 20  # a fixed count is cut to 20, as dev_run.py does
    assert model.resolve_options(cfg, "full", run_tag="mine")["RUN_TAG"] == "mine"
    assert cfg["options"]["ROUND_GRID"] == [300, 500, 800, 1200]  # the config itself is not changed
    with pytest.raises(ValueError):
        model.resolve_options(cfg, "turbo")


def test_cli_model_options():
    args = cli.build_parser().parse_args(["run", "--stages", "model", "--config", "x.json", "--run-tag", "t1", "--mode", "fast"])
    assert args.config == "x.json" and args.run_tag == "t1" and args.mode == "fast"
    assert cli.resolve_stages("model") == ["model"]


# ---------------------------------------------------------------------------
# rules of section 10
@pytest.fixture
def fc():
    """A tiny forecast frame: two Orion NA series around the 2027-07/08 shutdown and one other series."""
    dates = pd.to_datetime(["2026-11-01", "2027-06-01", "2027-07-01", "2027-08-01", "2027-09-01"])
    rows = []
    for sku, cust, reg in [("PTC-001", "Orion Driveline", "North America"), ("PTC-002", "Orion Driveline", "North America"),
                           ("PTC-001", "Orion Driveline", "Europe")]:
        for d in dates:
            rows.append({"Date": d, "SKU_ID": sku, "Region": reg, "Customer_Name": cust, "f": 10.0, "f_model": 10.0})
    df = pd.DataFrame(rows)
    df["rule"] = "model"
    return df


def test_eol_rule_zeroes_only_rows_after_eol(fc):
    adj = model.Adjustments(fc)
    after = np.zeros(len(fc), int)
    after[[3, 4]] = 1
    mask = model.eol_rule(adj, after)
    assert (fc.loc[mask, "f"] == 0).all() and (fc.loc[~mask, "f"] == 10).all()
    assert (fc.loc[mask, "rule"] == "EOL zero").all()
    assert adj.rows[0]["rows"] == 2 and adj.rows[0]["units_before"] == 20 and adj.rows[0]["units_after"] == 0


def test_orion_factor_only_on_orion_na_shutdown_months(fc):
    flag = ((fc["Customer_Name"] == "Orion Driveline") & (fc["Region"] == "North America")
            & fc["Date"].isin(pd.to_datetime(["2027-07-01", "2027-08-01"]))).astype(int).to_numpy()
    adj = model.Adjustments(fc)
    mask = model.orion_rule(adj, flag, 0.2, "x 0.200")
    assert mask.sum() == 4
    assert np.allclose(fc.loc[mask, "f"], 2.0) and (fc.loc[~mask, "f"] == 10.0).all()
    assert (fc["f_pre_orion"] == 10.0).all()
    assert set(fc.loc[mask, "Date"].dt.strftime("%Y-%m")) == {"2027-07", "2027-08"}
    assert set(fc.loc[fc["f"] != 10, "Region"]) == {"North America"}


def test_backorders_are_not_added(fc):
    te = pd.DataFrame({"roll_mean_12": 7.0, "lag_0": 9.0}, index=fc.index)
    so = pd.DataFrame({"Date": ["2026-10", "2026-10", "2026-09"], "SKU_ID": ["PTC-001", "XXX-999", "PTC-002"],
                       "Region": ["North America", "Europe", "North America"], "Backordered_Units": [5, 3, 4]})
    adj = model.Adjustments(fc)
    before = fc["f"].copy()
    bo, bo_tab, in_test = model.backorder_check(adj, so, fc, te)
    assert len(bo) == 2 and int(in_test.sum()) == 1
    assert (fc["f"] == before).all()
    assert adj.rows[-1]["change"] == 0.0 and adj.rows[-1]["rule"] == "back-orders (none added)"


def test_cold_start_forecast():
    ramp = np.arange(24, dtype=float)
    nh = np.array([True, True, True, False])
    out = model.cold_start_forecast(nh, [0, 5, 30, 1], [0.5, 0.5, 1.0, 1.0], [10, 10, 2, 2], ramp)
    assert out[0] == 0.0 and out[1] == pytest.approx(5 * 10 * 0.5) and out[2] == pytest.approx(23 * 2)
    assert np.isnan(out[3])


def test_quantile_band_keeps_the_order():
    f = np.array([10.0, 10.0, 0.0])
    lo, mid, hi = model.quantile_band(f, np.array([1.3, 0.5, 0.5]), np.array([0.8, 2.0, 2.0]))
    assert (lo <= mid).all() and (mid <= hi).all()
    assert lo[0] == 10.0 and hi[0] == 10.0  # ratios on the wrong side of 1 are capped at P50
    assert lo[1] == 5.0 and hi[1] == 20.0 and lo[2] == hi[2] == 0.0


# ---------------------------------------------------------------------------
# submission writer and validator
@pytest.fixture
def keys():
    return pd.DataFrame({"Date": ["2026-11", "2026-12", "2026-11"], "SKU_ID": ["A-1", "A-1", "B-2"],
                         "Region": ["Europe", "Europe", "Asia"]})


def _fc_for(keys, f):
    # forecast rows in a different order than test.csv
    fc = keys.iloc[::-1].reset_index(drop=True).assign(Date=lambda d: pd.to_datetime(d["Date"] + "-01"))
    fc["units"] = model.round_units(pd.Series(f))
    return fc


def test_round_units():
    r = model.round_units(np.array([0.4, 0.6, 2.5, 3.5]))
    assert r.dtype == np.int64 and r.tolist() == [0, 1, 2, 4]


def test_build_submission_in_test_order(keys):
    fc = _fc_for(keys, [3.4, 0.2, 7.6])  # B-2 2026-11, A-1 2026-12, A-1 2026-11
    sub = model.build_submission(keys, fc, np.zeros(3, int), model.SUBMISSION_COLUMNS, Checks("model"))
    assert list(sub.columns) == model.SUBMISSION_COLUMNS
    assert sub["Units_Sold_Forecast"].tolist() == [8, 0, 3] and sub["Units_Sold_Forecast"].dtype == np.int64
    assert (sub[["Date", "SKU_ID", "Region"]].to_numpy() == keys.to_numpy()).all()
    assert model.validate_submission(sub, keys) == []


def test_build_submission_rejects_a_missing_row(keys):
    fc = _fc_for(keys, [1, 2, 3]).iloc[:2]
    with pytest.raises(CheckFailed):
        model.build_submission(keys, fc, np.zeros(2, int), model.SUBMISSION_COLUMNS, Checks("model"))


def test_validate_submission_rejects_bad_files(keys):
    good = keys.assign(Units_Sold_Forecast=np.array([1, 2, 3], dtype=np.int64))
    assert model.validate_submission(good, keys) == []
    assert any("negative" in p for p in model.validate_submission(good.assign(Units_Sold_Forecast=[1, -2, 3]), keys))
    assert any("missing" in p for p in model.validate_submission(good.assign(Units_Sold_Forecast=[1, np.nan, 3]), keys))
    assert any("order" in p for p in model.validate_submission(good.iloc[[1, 0, 2]].reset_index(drop=True), keys))
    assert any("rows" in p for p in model.validate_submission(good.iloc[:2], keys))
    assert any("columns" in p for p in model.validate_submission(good.rename(columns={"Units_Sold_Forecast": "u"}), keys))
    sample = good.iloc[:1].copy()
    assert model.validate_submission(good, keys, sample) == []
    assert model.validate_submission(good, keys, sample.assign(SKU_ID="Z-9"))


# ---------------------------------------------------------------------------
# submission checks in the quality report
@pytest.fixture
def sub_root(tmp_path, keys):
    raw = tmp_path / "raw"
    raw.mkdir()
    keys.to_csv(raw / "test.csv", index=False)
    keys.iloc[:2].assign(Units_Sold_Forecast=50).to_csv(raw / "sample_submission.csv", index=False)
    paths = Paths.build(raw_dir=raw, out_root=tmp_path / "out")
    paths.outputs.mkdir(parents=True)
    paths.data_processed.mkdir(parents=True)
    keys.assign(Units_Sold_Forecast=[1, 2, 3]).to_csv(paths.outputs / "submission.csv", index=False)
    keys.assign(Product_Family="x", P10=[0, 1, 2], P50=[1, 2, 3], P90=[2, 4, 6]).to_csv(
        paths.outputs / "forecast_quantiles.csv", index=False)
    pd.DataFrame({"y": [1.0]}).to_parquet(paths.data_processed / "backtest_predictions.parquet")
    return paths


def _submission_checks(paths):
    items = []

    def soft(name, passed, observed=None, expected=None, detail=""):
        items.append({"name": name, "passed": bool(passed), "observed": observed})

    quality.submission_checks(paths, soft)
    return {c["name"]: c for c in items}


def test_submission_checks_pass(sub_root, monkeypatch):
    monkeypatch.setattr(model, "N_TEST", 3)
    checks = _submission_checks(sub_root)
    assert checks and all(c["passed"] for c in checks.values()), [n for n, c in checks.items() if not c["passed"]]
    assert "backtest_predictions.parquet present" in checks
    assert "forecast_quantiles: 0 <= P10 <= P50 <= P90" in checks


def test_submission_checks_catch_problems(sub_root, keys, monkeypatch):
    monkeypatch.setattr(model, "N_TEST", 3)
    keys.assign(Units_Sold_Forecast=[1, -2, 3]).to_csv(sub_root.outputs / "submission.csv", index=False)
    keys.assign(P10=[0, 3, 2], P50=[1, 2, 3], P90=[2, 4, 6]).to_csv(sub_root.outputs / "forecast_quantiles.csv", index=False)
    (sub_root.data_processed / "backtest_predictions.parquet").unlink()
    checks = _submission_checks(sub_root)
    failed = {n for n, c in checks.items() if not c["passed"]}
    assert {"submission: no negative forecast", "forecast_quantiles: 0 <= P10 <= P50 <= P90",
            "forecast_quantiles: same keys as the submission and P50 = Units_Sold_Forecast",
            "backtest_predictions.parquet present"} <= failed


def test_report_includes_submission_checks(sub_root):
    report = quality.build_report(sub_root, {"model": [{"stage": "model", "name": "x", "passed": True, "observed": None,
                                                        "expected": None, "detail": ""}]})
    assert quality.validate_report(report) == []
    names = [c["name"] for c in report["checks"]]
    assert "submission: 58,219 rows" in names  # 3 rows here, so this one fails
    assert report["status"] == "fail"
    assert report["outputs"]["submission.csv"]["rows"] == 3


# ---------------------------------------------------------------------------
# manifest
def test_manifest_records_stages_files_and_metrics(tmp_path):
    paths = Paths.build(raw_dir=tmp_path / "raw", out_root=tmp_path / "out")
    rec = manifest.Recorder(paths, ["features", "model"], "fast")
    rec.start_stage()
    paths.data_processed.mkdir(parents=True)
    pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}).to_parquet(paths.data_processed / "t.parquet")
    rec.end_stage("features", {"rows": 3}, 100.0)
    rec.start_stage()
    run_dir = paths.runs / "tag1"
    run_dir.mkdir(parents=True)
    (run_dir / "settings.json").write_text(json.dumps({
        "metrics": {"WAPE_backtest": 0.29, "WAPE_holdout": 0.28, "bias_backtest": -0.06, "bias_holdout": 0.05,
                    "units_P10": 1, "units_P50": 2, "units_P90": 3},
        "chosen": {"rounds": 800, "final_rounds": 800, "features": ["x", "y"]}, "finished": "2026-11-26 10:00:00"}), encoding="utf-8")
    pd.DataFrame({"Date": ["2026-11"] * 4, "Units_Sold_Forecast": [1, 2, 3, 4]}).to_csv(paths.outputs / "submission.csv", index=False)
    quality.io.write_json({"status": "pass"}, paths.data_quality_json)
    rec.end_stage("model", {"run_id": "tag1", "test_rows": 4}, 200.0)
    man = rec.write()
    back = json.loads(paths.manifest_json.read_text(encoding="utf-8"))
    assert back == man
    for key in ["schema_version", "status", "mode", "run_tag", "started", "finished", "git_commit", "git_dirty", "versions",
                "stages", "metrics", "metrics_mode", "metrics_finished", "pointers"]:
        assert key in man
    assert man["status"] == "finished" and man["mode"] == "fast" and man["run_tag"] == "tag1"
    assert man["metrics_mode"] == "fast" and man["metrics_finished"] == "2026-11-26 10:00:00"
    assert man["git_dirty"] in (True, False, None)
    assert [s["name"] for s in man["stages"]] == ["features", "model"]
    f0 = man["stages"][0]["files"]
    assert f0 == [{"path": "data/processed/t.parquet", "rows": 3, "columns": 2, "bytes": f0[0]["bytes"]}]
    model_files = {f["path"] for f in man["stages"][1]["files"]}
    assert "outputs/runs/tag1/settings.json" in model_files and "outputs/submission.csv" in model_files
    assert "reports/data_quality.json" not in model_files  # pointed to, not listed as a stage output
    assert man["metrics"]["WAPE_backtest"] == 0.29 and man["metrics"]["rounds"] == 800
    assert man["metrics"]["n_features"] == 2 and man["metrics"]["submission_rows"] == 4
    assert man["pointers"]["run_folder"] == "outputs/runs/tag1" and man["pointers"]["data_quality_json"] == "reports/data_quality.json"
    assert set(man["versions"]) == {"python", "numpy", "pandas", "pyarrow", "lightgbm"}

    # a later partial run without the model stage keeps the run tag and metrics of the previous manifest
    rec2 = manifest.Recorder(paths, ["clean"], "full")
    rec2.start_stage()
    rec2.end_stage("clean", {"rows": 1}, 50.0)
    man2 = rec2.write("failed", "boom")
    assert man2["status"] == "failed" and man2["error"] == "boom"
    assert [s["name"] for s in man2["stages"]] == ["clean"]
    assert man2["run_tag"] == "tag1" and man2["metrics_from_previous_run"] is True and man2["metrics"]["WAPE_holdout"] == 0.28
    # the metrics keep the mode and finish time of the fast run that produced them, not this call's mode
    assert man2["mode"] == "full" and man2["metrics_mode"] == "fast" and man2["metrics_finished"] == "2026-11-26 10:00:00"
    rec3 = manifest.Recorder(paths, ["eda"], "full")
    rec3.start_stage()
    rec3.end_stage("eda", {}, 50.0)
    assert rec3.write()["metrics_mode"] == "fast"  # still carried over after a second partial run


def test_git_dirty_ignores_untracked_files(tmp_path):
    import shutil
    import subprocess
    if shutil.which("git") is None:
        pytest.skip("git not available")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run(git + ["init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "code.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(git + ["add", "code.py"], cwd=tmp_path, check=True)
    subprocess.run(git + ["commit", "-q", "-m", "init"], cwd=tmp_path, check=True)
    (tmp_path / "notes.txt").write_text("untracked\n", encoding="utf-8")
    assert manifest.git_dirty(tmp_path) is False
    (tmp_path / "code.py").write_text("x = 2\n", encoding="utf-8")
    assert manifest.git_dirty(tmp_path) is True
