"""The data-quality report: layout, status logic, strict JSON and carry-over of stage checks."""
import json

import numpy as np
import pandas as pd
import pytest

from celeris_forecast import quality
from celeris_forecast.config import Paths
from celeris_forecast.quality import CheckFailed, Checks


@pytest.fixture
def mini_root(tmp_path):
    """An output root with a tiny clean_monthly, cleaning summary, register and raw folder."""
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame({"Date": ["2026-11"], "SKU_ID": ["THM-001"], "Region": ["Europe"]}).to_csv(raw / "test.csv", index=False)
    paths = Paths.build(raw_dir=raw, out_root=tmp_path / "out")
    dp = paths.data_processed
    dp.mkdir(parents=True)
    pd.DataFrame({"Date": pd.to_datetime(["2019-01-01", "2026-10-01"]), "SKU_ID": ["THM-001"] * 2,
                  "Region": ["Europe"] * 2, "Units_Demand": [1.0, np.nan]}).to_parquet(dp / "clean_monthly.parquet", index=False)
    pd.DataFrame({"File": ["train", "macro"], "Issue_ID": [1, 31], "Category": ["Data error"] * 2}).to_csv(
        dp / "anomaly_register.csv", index=False)
    paths.reports_cleaning.mkdir(parents=True)
    pd.DataFrame({"Issue_ID": [1], "Issue": ["Duplicate"], "File": ["train"], "Category": ["Data error"],
                  "Rows_Before": [3], "Rows_Changed_Or_Flagged": [3], "Action": ["Dropped"]}).to_csv(
        paths.reports_cleaning / "cleaning_summary.csv", index=False)
    return paths


def stage_checks(passed=True):
    c = Checks("clean")
    c.check("ok", True, np.int64(3), 3)
    c.check("float nan becomes null", True, float("nan"), None)
    if not passed:
        with pytest.raises(CheckFailed):
            c.check("broken", False, 1, 0)
    return {"clean": c.items}


def test_report_validates_and_passes(mini_root):
    report = quality.build_report(mini_root, stage_checks(), mode="fast")
    assert quality.validate_report(report) == []
    assert report["status"] == "pass" and report["mode"] == "fast"
    assert report["counts"]["failed"] == 0 and report["counts"]["checks"] == len(report["checks"])
    for c in report["checks"]:
        assert set(quality.CHECK_FIELDS) <= set(c)
        assert isinstance(c["passed"], bool)
    assert {c["stage"] for c in report["checks"]} == {"clean", "quality"}
    assert report["raw_inputs"][0]["file"] == "test.csv" and report["raw_inputs"][0]["rows"] == 1
    assert report["issues"][0]["Issue_ID"] == 1
    assert report["anomalies"]["by_file"] == {"macro": 1, "train": 1}
    assert report["outputs"]["clean_monthly.parquet"]["rows"] == 2


def test_one_failed_check_fails_the_report(mini_root):
    report = quality.build_report(mini_root, stage_checks(passed=False))
    assert report["status"] == "fail"
    assert report["counts"]["failed"] == 1
    assert quality.validate_report(report) == []
    report["status"] = "pass"
    assert quality.validate_report(report)  # a status that contradicts the checks is reported


def test_generic_check_catches_negative_demand(mini_root):
    pd.DataFrame({"Date": pd.to_datetime(["2019-01-01", "2026-10-01"]), "SKU_ID": ["THM-001"] * 2,
                  "Region": ["Europe"] * 2, "Units_Demand": [1.0, -2.0]}).to_parquet(
        mini_root.data_processed / "clean_monthly.parquet", index=False)
    report = quality.build_report(mini_root, stage_checks())
    failed = [c["name"] for c in report["checks"] if not c["passed"]]
    assert failed == ["clean_monthly: no negative Units_Demand"]
    assert report["status"] == "fail"


def test_json_round_trip_and_checks_csv(mini_root):
    report = quality.run(mini_root, stage_checks())
    text = mini_root.data_quality_json.read_text(encoding="utf-8")
    assert "NaN" not in text
    back = json.loads(text)
    assert back == json.loads(json.dumps(report, sort_keys=True))
    assert list(back) == sorted(back)
    nan_check = [c for c in back["checks"] if c["name"] == "float nan becomes null"][0]
    assert nan_check["observed"] is None
    flat = pd.read_csv(mini_root.data_quality_checks_csv)
    assert list(flat.columns) == quality.CHECK_FIELDS and len(flat) == len(back["checks"])


def test_stage_checks_carry_over(mini_root):
    quality.run(mini_root, stage_checks())
    eda = Checks("eda")
    eda.check("eda ok", True)
    report = quality.run(mini_root, {"eda": eda.items})
    stages = [c["stage"] for c in report["checks"]]
    assert stages.count("clean") == 2 and stages.count("eda") == 1
    assert stages == sorted(stages, key=quality.STAGE_ORDER.index)


def test_missing_keys_are_reported():
    assert "missing key: checks" in quality.validate_report({"status": "pass"})
    bad = {k: [] for k in quality.REQUIRED_KEYS}
    bad.update(status="pass", checks=[{"stage": "clean", "name": "x"}])
    assert any("missing fields" in p for p in quality.validate_report(bad))
