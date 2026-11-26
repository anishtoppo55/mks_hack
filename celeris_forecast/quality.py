"""Runtime checks and the machine-readable data-quality report.

`Checks` records the notebook asserts that each stage keeps as runtime checks. A failed check
is recorded first and then raised as `CheckFailed`, so the report can still show it.

`build_report` assembles reports/data_quality.json. Fields (keys are written sorted):

- schema_version (int): version of this layout, 1.
- generated_at (str): UTC time the report was built, ISO 8601.
- mode (str): pipeline mode of the run that built the report ("full" or "fast").
- status (str): "pass" if every check passed, otherwise "fail".
- counts (object): checks, passed, failed (ints), and checks_by_stage {stage: {checks, failed}}.
- raw_inputs (list): one entry per CSV in the raw folder, sorted by file name:
  file (str), rows (int, data rows without the header), columns (int), md5 (str).
- issues (list): the rows of reports/cleaning/cleaning_summary.csv as records with
  Issue_ID, Issue, File, Category, Rows_Before, Rows_Changed_Or_Flagged, Action.
- anomalies (object): counts from data/processed/anomaly_register.csv:
  total_rows (int), by_category {Category: rows}, by_file {File: rows}, by_issue {Issue_ID: rows}.
- outputs (object): {file name: {rows, columns, path, source}} for every cleaned, EDA and feature
  table that exists; path is relative to its root and source says which root holds it
  ("out_root", or "inputs_root" when a partial run reads upstream tables from --inputs-root).
  The generic checks, issues and anomalies use the same lookup.
- checks (list): one record per check, ordered by stage then recording order:
  stage (str: clean, eda, features, model or quality), name (str), passed (bool),
  observed and expected (JSON values or null), detail (str). When a stage raised an error, its
  checks end with one failed check "pipeline: stage <name> finished" (observed is the error), so the
  report fails closed after any crash, not only after a failed recorded check.

Checks of stages that did not run in the current call are carried over from the existing
data_quality.json, so a partial run (for example `--stages features`) keeps the clean and eda
checks. The failure check of a crashed stage is carried over with that stage's checks, so it stays
(also through `python -m celeris_forecast quality` and runs of other stages) until that stage runs again. The `quality` stage holds the generic checks that are recomputed every time:
unique keys in clean_monthly, no negative Units_Demand, Date range 2019-01 to 2026-10, and
every test.csv key covered by features_test (once features_test exists), and, once
outputs/submission.csv exists, the submission checks (names start with "submission:"):
58,219 rows in test.csv order, columns Date, SKU_ID, Region, Units_Sold_Forecast,
non-negative integers, no missing values, keys equal to sample_submission.csv; forecast_quantiles.csv
in the same order with P10 <= P50 <= P90 and P50 equal to the submission; backtest_predictions.parquet
present. The model stage records its own runtime checks under stage "model" (the 05_modeling asserts).

reports/data_quality_checks.csv is the same check list as a flat table (one row per check,
columns stage, name, passed, observed, expected, detail; observed and expected as JSON text).
NaN values never appear in the JSON: they are written as null.
"""
import datetime as _dt
import hashlib
import json
import math

import numpy as np
import pandas as pd

from . import io

SCHEMA_VERSION = 1
CHECK_FIELDS = ["stage", "name", "passed", "observed", "expected", "detail"]
STAGE_ORDER = ["clean", "eda", "features", "model", "quality", "pipeline"]
REQUIRED_KEYS = ["schema_version", "generated_at", "mode", "status", "counts", "raw_inputs", "issues",
                 "anomalies", "outputs", "checks"]

OUTPUT_FILES = [
    ("data/processed", "clean_monthly.parquet"),
    ("data/processed", "sku_master_clean.parquet"),
    ("data/processed", "stockouts_clean.parquet"),
    ("data/processed", "macro_clean.parquet"),
    ("data/processed", "events_clean.parquet"),
    ("data/processed", "events_monthly.parquet"),
    ("data/processed", "anomaly_register.csv"),
    ("reports/cleaning", "cleaning_summary.csv"),
    ("data/processed", "series_profile.parquet"),
    ("reports/eda", "seasonal_index_region.csv"),
    ("reports/eda", "seasonal_index_family_region.csv"),
    ("reports/eda", "intermittency_by_series.csv"),
    ("reports/eda", "powertrain_trend.csv"),
    ("reports/eda", "macro_lag_correlations.csv"),
    ("reports/eda", "macro_best_lag.csv"),
    ("reports/eda", "launch_curves.csv"),
    ("data/processed", "features_train.parquet"),
    ("data/processed", "features_test.parquet"),
    ("data/processed", "features_pc_uplift.parquet"),
    ("data/processed", "cold_start_base.csv"),
    ("reports/features", "feature_dictionary.csv"),
    ("reports/features", "origin_summary.csv"),
    ("data/processed", "backtest_predictions.parquet"),
    ("reports/modeling", "backtest_metrics.csv"),
    ("reports/modeling", "experiments.csv"),
    ("reports/modeling", "gbm_fits.csv"),
    ("outputs", "submission.csv"),
    ("outputs", "forecast_quantiles.csv"),
    ("outputs/runs", "run_log.csv"),
]


class CheckFailed(AssertionError):
    """A recorded runtime check did not pass."""


def to_jsonable(value):
    """Convert numpy, pandas and float values to plain JSON values; NaN and inf become None."""
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, (pd.Timestamp, _dt.datetime, _dt.date)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, np.ndarray, pd.Series, pd.Index)):
        items = list(value)
        if isinstance(value, set):
            items = sorted(items, key=str)
        return [to_jsonable(v) for v in items]
    if np.ndim(value) == 0 and pd.isna(value):
        return None
    return str(value)


class Checks:
    """Collects runtime checks for one stage. `check` raises CheckFailed after recording a failure."""

    def __init__(self, stage):
        self.stage = stage
        self.items = []

    def check(self, name, passed, observed=None, expected=None, detail=""):
        record = {"stage": self.stage, "name": name, "passed": bool(passed), "observed": to_jsonable(observed),
                  "expected": to_jsonable(expected), "detail": detail}
        self.items.append(record)
        if not record["passed"]:
            raise CheckFailed(f"[{self.stage}] check failed: {name} (observed {record['observed']!r}, "
                              f"expected {record['expected']!r}) {detail}".strip())
        return True


# ---------------------------------------------------------------------------
def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def raw_inputs(raw_dir):
    rows = []
    for path in sorted(raw_dir.glob("*.csv")):
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        rows.append({"file": path.name, "rows": len(df), "columns": df.shape[1], "md5": _md5(path)})
    return rows


def _table_shape(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        meta = pq.read_metadata(path)
        return meta.num_rows, meta.num_columns
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return len(df), df.shape[1]


def _locate(paths, folder, name):
    """Path of an output file: under out_root, else under inputs_root (for partial runs), else None."""
    for root, source in [(paths.out_root, "out_root"), (paths.input_root, "inputs_root")]:
        p = root / folder / name
        if p.exists():
            return p, source
    return None, None


def output_shapes(paths):
    out = {}
    for folder, name in OUTPUT_FILES:
        path, source = _locate(paths, folder, name)
        if path is not None:
            rows, cols = _table_shape(path)
            out[name] = {"rows": int(rows), "columns": int(cols), "path": f"{folder}/{name}", "source": source}
    return out


def issues_records(paths):
    path, _ = _locate(paths, "reports/cleaning", "cleaning_summary.csv")
    if path is None:
        return []
    df = pd.read_csv(path, keep_default_na=False)
    return [to_jsonable(r) for r in df.to_dict(orient="records")]


def anomaly_counts(paths):
    path, _ = _locate(paths, "data/processed", "anomaly_register.csv")
    if path is None:
        return {"total_rows": 0, "by_category": {}, "by_file": {}, "by_issue": {}}
    reg = pd.read_csv(path, usecols=["File", "Issue_ID", "Category"], keep_default_na=False)
    count = lambda col: {str(k): int(v) for k, v in reg.groupby(col).size().sort_index().items()}
    return {"total_rows": len(reg), "by_category": count("Category"), "by_file": count("File"), "by_issue": count("Issue_ID")}


def generic_checks(paths):
    """Checks recomputed from the written files every time the report is built."""
    checks = Checks("quality")
    items = checks.items

    def soft(name, passed, observed=None, expected=None, detail=""):
        try:
            checks.check(name, passed, observed, expected, detail)
        except CheckFailed:
            pass

    cm_path, _ = _locate(paths, "data/processed", "clean_monthly.parquet")
    if cm_path is not None:
        cm = pd.read_parquet(cm_path, columns=["Date", "SKU_ID", "Region", "Units_Demand"])
        n_dup = int(cm.duplicated(["Date", "SKU_ID", "Region"]).sum())
        soft("clean_monthly: Date-SKU-Region keys unique", n_dup == 0, n_dup, 0)
        n_neg = int((cm["Units_Demand"] < 0).sum())
        soft("clean_monthly: no negative Units_Demand", n_neg == 0, n_neg, 0)
        lo, hi = cm["Date"].min(), cm["Date"].max()
        soft("clean_monthly: Date range 2019-01 to 2026-10",
             lo == pd.Timestamp("2019-01-01") and hi == pd.Timestamp("2026-10-01"),
             f"{lo:%Y-%m} to {hi:%Y-%m}", "2019-01 to 2026-10")
        del cm
    else:
        soft("clean_monthly: file exists", False, None, "data/processed/clean_monthly.parquet")

    ft_path, _ = _locate(paths, "data/processed", "features_test.parquet")
    test_path = paths.raw("test.csv")
    if ft_path is not None and test_path.exists():
        ft = pd.read_parquet(ft_path, columns=["Date", "SKU_ID", "Region"])
        test = pd.read_csv(test_path, usecols=["Date", "SKU_ID", "Region"], dtype=str)
        keys = pd.DataFrame({"Date": ft["Date"].dt.strftime("%Y-%m"), "SKU_ID": ft["SKU_ID"].astype(str),
                             "Region": ft["Region"].astype(str)})
        covered = pd.MultiIndex.from_frame(test).isin(pd.MultiIndex.from_frame(keys))
        soft("features_test: covers every test.csv key", covered.all(), int((~covered).sum()), 0,
             f"{len(test)} test rows, {len(ft)} feature rows")

    submission_checks(paths, soft)
    return items


def submission_checks(paths, soft):
    """Checks of outputs/submission.csv and forecast_quantiles.csv against test.csv and sample_submission.csv."""
    from .model import N_TEST, SUBMISSION_COLUMNS, validate_submission

    sub_path, _ = _locate(paths, "outputs", "submission.csv")
    test_path, sample_path = paths.raw("test.csv"), paths.raw("sample_submission.csv")
    if sub_path is None or not test_path.exists():
        return
    test = pd.read_csv(test_path, usecols=["Date", "SKU_ID", "Region"], dtype=str)
    sub = pd.read_csv(sub_path)
    sample = pd.read_csv(sample_path) if sample_path.exists() else None
    soft("submission: 58,219 rows", len(sub) == N_TEST == len(test), len(sub), N_TEST)
    soft("submission: columns Date, SKU_ID, Region, Units_Sold_Forecast", list(sub.columns) == SUBMISSION_COLUMNS,
         list(sub.columns), SUBMISSION_COLUMNS)
    if list(sub.columns) != SUBMISSION_COLUMNS:
        return
    order_ok = len(sub) == len(test) and bool((sub[["Date", "SKU_ID", "Region"]].astype(str).to_numpy() == test.to_numpy()).all())
    soft("submission: keys in test.csv order", order_ok, order_ok, True)
    n_na = int(sub.isna().sum().sum())
    soft("submission: no missing values", n_na == 0, n_na, 0)
    u = sub["Units_Sold_Forecast"]
    soft("submission: Units_Sold_Forecast are integers", u.dtype.kind == "i", str(u.dtype), "int64")
    n_neg = int((u < 0).sum()) if u.dtype.kind in "if" else None
    soft("submission: no negative forecast", n_neg == 0, n_neg, 0)
    if sample is not None:
        problems = [p for p in validate_submission(sub, test, sample) if "sample_submission" in p]
        soft("submission: columns and keys match sample_submission.csv", not problems, problems, [])
    q_path, _ = _locate(paths, "outputs", "forecast_quantiles.csv")
    if q_path is None:
        soft("forecast_quantiles: file exists", False, None, "outputs/forecast_quantiles.csv")
    else:
        q = pd.read_csv(q_path)
        cols_ok = {"P10", "P50", "P90"} <= set(q.columns) and len(q) == len(sub)
        soft("forecast_quantiles: P10, P50, P90 columns, one row per submission row", cols_ok, [len(q), list(q.columns)])
        if cols_ok:
            bad = int(((q["P10"] > q["P50"]) | (q["P50"] > q["P90"]) | (q["P10"] < 0) | q[["P10", "P50", "P90"]].isna().any(axis=1)).sum())
            soft("forecast_quantiles: 0 <= P10 <= P50 <= P90", bad == 0, bad, 0)
            same = bool((q[["Date", "SKU_ID", "Region"]].astype(str).to_numpy() == sub[["Date", "SKU_ID", "Region"]].astype(str).to_numpy()).all()
                        and (q["P50"].to_numpy() == u.to_numpy()).all())
            soft("forecast_quantiles: same keys as the submission and P50 = Units_Sold_Forecast", same, same, True)
    bp_path, _ = _locate(paths, "data/processed", "backtest_predictions.parquet")
    soft("backtest_predictions.parquet present", bp_path is not None, None if bp_path is None else bp_path.name,
         "data/processed/backtest_predictions.parquet")


def _previous_checks(paths):
    path = paths.data_quality_json
    if not path.exists():
        return []
    try:
        return list(io.read_json(path).get("checks", []))
    except (ValueError, OSError):
        return []


def build_report(paths, stage_checks=None, mode="full"):
    """Build the report dict. `stage_checks` maps stage name to its recorded check list."""
    # quality checks are recomputed; stage "pipeline" is the old place of the crash check (before it moved
    # under the crashed stage), dropped by the next pipeline run
    fresh = {"quality"} if stage_checks is None else {"quality", "pipeline"}
    stage_checks = dict(stage_checks or {})
    checks = [c for c in _previous_checks(paths) if c.get("stage") not in stage_checks and c.get("stage") not in fresh]
    for items in stage_checks.values():
        checks.extend(items)
    checks.extend(generic_checks(paths))
    rank = {s: i for i, s in enumerate(STAGE_ORDER)}
    checks = sorted(checks, key=lambda c: rank.get(c["stage"], len(rank)))  # stable within a stage
    checks = [{k: to_jsonable(c.get(k)) if k not in ("name", "detail", "stage") else str(c.get(k) or "")
               for k in CHECK_FIELDS} for c in checks]
    for c in checks:
        c["passed"] = bool(c["passed"])
    return finalize_report({
        "schema_version": SCHEMA_VERSION,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat(),
        "mode": mode,
        "raw_inputs": raw_inputs(paths.raw_dir) if paths.raw_dir.exists() else [],
        "issues": issues_records(paths),
        "anomalies": anomaly_counts(paths),
        "outputs": output_shapes(paths),
        "checks": checks,
    })


def finalize_report(report):
    """Recompute status and counts from report['checks']."""
    checks = report["checks"]
    failed = [c for c in checks if not c["passed"]]
    by_stage = {}
    for c in checks:
        s = by_stage.setdefault(c["stage"], {"checks": 0, "failed": 0})
        s["checks"] += 1
        s["failed"] += 0 if c["passed"] else 1
    report["counts"] = {"checks": len(checks), "passed": len(checks) - len(failed), "failed": len(failed),
                        "checks_by_stage": by_stage}
    report["status"] = "pass" if checks and not failed else "fail"
    return to_jsonable(report)


def validate_report(report):
    """Return a list of problems; an empty list means the report has the documented layout."""
    problems = [f"missing key: {k}" for k in REQUIRED_KEYS if k not in report]
    for i, c in enumerate(report.get("checks", [])):
        missing = [k for k in CHECK_FIELDS if k not in c]
        if missing:
            problems.append(f"check {i} missing fields {missing}")
        elif not isinstance(c["passed"], bool):
            problems.append(f"check {i} passed is not a bool")
    if report.get("status") not in ("pass", "fail"):
        problems.append("status must be 'pass' or 'fail'")
    elif "checks" in report:
        expected = "pass" if report["checks"] and all(c.get("passed") for c in report["checks"]) else "fail"
        if report["status"] != expected:
            problems.append(f"status {report['status']} does not match the checks ({expected})")
    try:
        json.dumps(report, allow_nan=False)
    except ValueError as exc:
        problems.append(f"not strict JSON: {exc}")
    return problems


def checks_frame(report):
    rows = [{**c, "observed": json.dumps(c["observed"], sort_keys=True), "expected": json.dumps(c["expected"], sort_keys=True)}
            for c in report["checks"]]
    return pd.DataFrame(rows, columns=CHECK_FIELDS)


def write_report(paths, report):
    io.write_json(report, paths.data_quality_json)
    io.write_csv(checks_frame(report), paths.data_quality_checks_csv)
    return paths.data_quality_json


def run(paths, stage_checks=None, mode="full"):
    """Build and write the report. Returns the report dict."""
    report = build_report(paths, stage_checks, mode)
    write_report(paths, report)
    return report
