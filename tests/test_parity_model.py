"""Slow parity test: the model stage in fast mode equals the notebook code run through dev_run.py with DEV_FAST=1.

Both sides read the same inputs (the existing data/processed, reports/eda, reports/features and student_data,
read-only) and write only under a pytest tmp folder:

1. `python -m celeris_forecast run --stages model --mode fast --inputs-root <root> --out-root <tmp>/pipeline`
2. `DEV_FAST=1 DEV_OUT=<tmp>/notebook DEV_RUN_TAG=r5_level_fast python .agents/tasks/task-modeling-notebook/dev_run.py`

They run one after the other (not in parallel) because each needs about 2 GB of memory. submission.csv and
forecast_quantiles.csv must be byte-identical; backtest_metrics.csv, experiments.csv, gbm_fits.csv (without
the timing column), backtest_predictions.parquet, settings.json (without timestamps and runtimes) and the
published copies are compared by content.

Run with: python -m pytest -q -m slow tests/test_parity_model.py
"""
import json
import os
import subprocess
import sys
import tempfile

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from celeris_forecast.config import ROOT

pytestmark = pytest.mark.slow

RUN_TAG = "r5_level_fast"
DEV_RUN = ROOT / ".agents" / "tasks" / "task-modeling-notebook" / "dev_run.py"
INPUTS = ["data/processed/features_train.parquet", "data/processed/features_test.parquet",
          "data/processed/features_pc_uplift.parquet", "data/processed/clean_monthly.parquet",
          "data/processed/sku_master_clean.parquet", "data/processed/cold_start_base.csv",
          "reports/features/feature_dictionary.csv", "reports/eda/launch_curves.csv", "student_data/test.csv",
          "student_data/sample_submission.csv", "student_data/inventory_stockouts.csv"]
TIMING = {"gbm_fits.csv": ["seconds"], "run_log.csv": ["finished", "minutes"]}


def _env(**extra):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
               MPLCONFIGDIR=os.environ.get("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl")))
    env.update(extra)
    return env


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    if not DEV_RUN.exists():
        pytest.skip(f"dev_run.py not found at {DEV_RUN.relative_to(ROOT)} (.agents/tasks/ is local only, "
                    "not in the repository or the source zip)")
    missing = [f for f in INPUTS if not (ROOT / f).exists()]
    if missing:
        pytest.skip(f"inputs missing: {missing}")
    base = tmp_path_factory.mktemp("parity_model")
    pipe, nb = base / "pipeline", base / "notebook"
    cmd = [sys.executable, "-m", "celeris_forecast", "run", "--stages", "model", "--mode", "fast",
           "--inputs-root", str(ROOT), "--out-root", str(pipe)]
    r = subprocess.run(cmd, cwd=ROOT, env=_env(), capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    r = subprocess.run([sys.executable, str(DEV_RUN)], cwd=ROOT, capture_output=True, text=True,
                       env=_env(DEV_FAST="1", DEV_OUT=str(nb), DEV_RUN_TAG=RUN_TAG))
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return {"pipe": pipe, "nb": nb,
            "pipe_run": pipe / "outputs" / "runs" / RUN_TAG, "nb_run": nb / "outputs" / "runs" / RUN_TAG}


def _csv(path, drop=()):
    df = pd.read_csv(path)
    return df.drop(columns=[c for c in drop if c in df.columns])


@pytest.mark.parametrize("name", ["submission.csv", "forecast_quantiles.csv"])
def test_forecast_files_identical(runs, name):
    a, b = (runs["pipe_run"] / name).read_bytes(), (runs["nb_run"] / name).read_bytes()
    assert a == b, f"{name} differs"
    assert_frame_equal(pd.read_csv(runs["pipe_run"] / name), pd.read_csv(runs["nb_run"] / name), check_exact=True)


@pytest.mark.parametrize("name", ["backtest_metrics.csv", "experiments.csv", "gbm_fits.csv"])
def test_backtest_tables_equal(runs, name):
    drop = TIMING.get(name, [])
    assert_frame_equal(_csv(runs["pipe_run"] / name, drop), _csv(runs["nb_run"] / name, drop), check_exact=True)


def test_backtest_predictions_equal(runs):
    a = pd.read_parquet(runs["pipe_run"] / "backtest_predictions.parquet")
    b = pd.read_parquet(runs["nb_run"] / "backtest_predictions.parquet")
    assert_frame_equal(a, b, check_exact=True)


def test_run_log_equal(runs):
    drop = TIMING["run_log.csv"]
    a = _csv(runs["pipe"] / "outputs" / "runs" / "run_log.csv", drop)
    b = _csv(runs["nb"] / "outputs" / "runs" / "run_log.csv", drop)
    assert_frame_equal(a, b, check_exact=True)


def test_settings_equal(runs):
    a = json.loads((runs["pipe_run"] / "settings.json").read_text(encoding="utf-8"))
    b = json.loads((runs["nb_run"] / "settings.json").read_text(encoding="utf-8"))
    for d in (a, b):
        d.pop("finished")
        d["metrics"].pop("minutes")
        d["chosen"]["final_fit"].pop("seconds")
    assert a == b


@pytest.mark.parametrize("pipe_rel, nb_rel", [
    ("outputs/submission.csv", "outputs/submission.csv"),
    ("outputs/forecast_quantiles.csv", "outputs/forecast_quantiles.csv"),
    ("reports/modeling/backtest_metrics.csv", "backtest_metrics.csv"),
    ("reports/modeling/experiments.csv", "experiments.csv"),
])
def test_published_copies_equal(runs, pipe_rel, nb_rel):
    assert (runs["pipe"] / pipe_rel).read_bytes() == (runs["nb"] / nb_rel).read_bytes()


def test_quality_and_manifest(runs):
    report = json.loads((runs["pipe"] / "reports" / "data_quality.json").read_text(encoding="utf-8"))
    failed = [c["name"] for c in report["checks"] if not c["passed"]]
    assert report["status"] == "pass", failed
    names = {c["name"] for c in report["checks"]}
    assert {"submission: 58,219 rows", "forecast_quantiles: 0 <= P10 <= P50 <= P90"} <= names
    assert any(c["stage"] == "model" for c in report["checks"])
    man = json.loads((runs["pipe"] / "outputs" / "pipeline_manifest.json").read_text(encoding="utf-8"))
    assert man["status"] == "finished" and man["run_tag"] == RUN_TAG and man["mode"] == "fast"
    assert [s["name"] for s in man["stages"]] == ["model"]
    assert man["metrics"]["submission_rows"] == 58_219 and man["metrics"]["rounds"] in (10, 20)
