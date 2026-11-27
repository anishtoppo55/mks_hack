"""Slow parity test: the clean, eda and features stages reproduce the notebook outputs by content.

Runs `python -m celeris_forecast run --stages clean,eda,features` in a subprocess with
--out-root under a pytest tmp folder and --raw-dir student_data, then compares every produced
table with the files under data/processed, reports/cleaning, reports/eda and reports/features.
Big parquet tables are compared one column at a time, so two full copies of features_train are
never held in memory.

Run with: python -m pytest -q -m slow tests/test_parity_stages.py
"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from pandas.testing import assert_series_equal

from celeris_forecast.config import ROOT

pytestmark = pytest.mark.slow

REFERENCE = {
    "data/processed": ["clean_monthly.parquet", "sku_master_clean.parquet", "stockouts_clean.parquet", "macro_clean.parquet",
                       "events_clean.parquet", "events_monthly.parquet", "anomaly_register.csv", "series_profile.parquet",
                       "features_train.parquet", "features_test.parquet", "features_pc_uplift.parquet", "cold_start_base.csv"],
    "reports/cleaning": ["cleaning_summary.csv"],
    "reports/eda": ["seasonal_index_region.csv", "seasonal_index_family_region.csv", "intermittency_by_series.csv",
                    "powertrain_trend.csv", "macro_lag_correlations.csv", "macro_best_lag.csv", "launch_curves.csv"],
    "reports/features": ["feature_dictionary.csv", "origin_summary.csv"],
}
FILES = [f"{folder}/{name}" for folder, names in REFERENCE.items() for name in names]
EXPECTED_SHAPES = {
    "data/processed/clean_monthly.parquet": (245_537, None),
    "data/processed/anomaly_register.csv": (70_954, None),
    "data/processed/series_profile.parquet": (3_093, None),
    "data/processed/features_train.parquet": (1_040_076, 100),
    "data/processed/features_test.parquet": (58_219, 95),
}


@pytest.fixture(scope="module")
def pipeline_out(tmp_path_factory):
    missing = [f for f in FILES if not (ROOT / f).exists()]
    if missing:
        pytest.skip(f"reference notebook outputs missing: {missing}")
    if not (ROOT / "student_data" / "train.csv").exists():
        pytest.skip("student_data/train.csv missing")
    out = tmp_path_factory.mktemp("pipeline")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(
        [sys.executable, "-m", "celeris_forecast", "run", "--stages", "clean,eda,features", "--out-root", str(out),
         "--raw-dir", str(ROOT / "student_data")],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=1500)
    print(proc.stdout)
    assert proc.returncode == 0, proc.stderr[-4000:]
    return out


def assert_column_equal(got, ref, name):
    assert got.dtype == ref.dtype, f"{name}: dtype {got.dtype} != {ref.dtype}"
    if pd.api.types.is_float_dtype(ref.dtype):
        assert_series_equal(got, ref, check_exact=False, rtol=1e-9, atol=0, obj=name)
    else:
        assert_series_equal(got, ref, check_exact=True, obj=name)


def compare_parquet(got_path, ref_path):
    got_schema, ref_schema = pq.read_schema(got_path), pq.read_schema(ref_path)
    assert got_schema.names == ref_schema.names, "column names or order differ"
    assert pq.read_metadata(got_path).num_rows == pq.read_metadata(ref_path).num_rows, "row counts differ"
    for col in ref_schema.names:
        got = pd.read_parquet(got_path, columns=[col])[col]
        ref = pd.read_parquet(ref_path, columns=[col])[col]
        assert_column_equal(got, ref, col)
        del got, ref


def compare_csv(got_path, ref_path):
    got, ref = pd.read_csv(got_path, low_memory=False), pd.read_csv(ref_path, low_memory=False)
    assert list(got.columns) == list(ref.columns), "column names or order differ"
    assert len(got) == len(ref), f"row counts differ: {len(got)} vs {len(ref)}"
    for col in ref.columns:
        assert_column_equal(got[col], ref[col], col)


@pytest.mark.parametrize("rel", FILES)
def test_table_matches_notebook_output(pipeline_out, rel):
    got_path, ref_path = pipeline_out / rel, ROOT / rel
    assert got_path.exists(), f"pipeline did not write {rel}"
    if rel.endswith(".parquet"):
        compare_parquet(got_path, ref_path)
        shape = (pq.read_metadata(got_path).num_rows, pq.read_metadata(got_path).num_columns)
    else:
        compare_csv(got_path, ref_path)
        df = pd.read_csv(got_path, usecols=[0])
        shape = (len(df), None)
    if rel in EXPECTED_SHAPES:
        rows, cols = EXPECTED_SHAPES[rel]
        assert shape[0] == rows
        if cols is not None:
            assert shape[1] == cols


def test_data_quality_report(pipeline_out):
    path = pipeline_out / "reports" / "data_quality.json"
    assert path.exists()
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["status"] == "pass", [c for c in report["checks"] if not c["passed"]]
    assert len(report["issues"]) == 35
    for key in ["raw_inputs", "anomalies", "outputs", "checks"]:
        assert report[key]
    assert report["anomalies"]["total_rows"] == 70_954
    stages = {c["stage"] for c in report["checks"]}
    assert {"clean", "eda", "features", "quality"} <= stages
    checks_csv = pd.read_csv(pipeline_out / "reports" / "data_quality_checks.csv")
    assert len(checks_csv) == len(report["checks"]) and bool(np.all(checks_csv["passed"]))
