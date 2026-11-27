"""outputs/pipeline_manifest.json: what the last pipeline run did and where its results are.

The dashboard reads this file first. It is written at the end of every `python -m celeris_forecast run`
(also after a partial --stages run, and after a failed run with status "failed"). Keys are written sorted.

Fields:

- schema_version (int): version of this layout, 1.
- status (str): "finished" if every requested stage ran, "failed" if a stage raised.
- error (str or null): the error message of a failed run.
- mode (str): "full" or "fast".
- run_tag (str or null): run id of the model stage (folder outputs/runs/<run_tag>/). When the model stage did
  not run in this call, the value of the previous manifest is kept and metrics_from_previous_run is true.
- started, finished (str): local start and end time of the run, ISO 8601 with seconds.
- seconds (float): total runtime.
- git_commit (str or null): `git rev-parse HEAD` of the workspace, null if git is not available.
- git_dirty (bool or null): true if `git status --porcelain --untracked-files=no` lists a change to a tracked
  file, so the code that ran may differ from git_commit; untracked files (task notes, caches) are ignored;
  null if git is not available.
- versions (object): python, numpy, pandas, pyarrow, lightgbm version strings (null if not importable).
- out_root, raw_dir (str): absolute folders of the run; inputs_root (str or null) if upstream tables were
  read from another root.
- stages_requested (list of str): the stages of this call, in pipeline order.
- stages (list): one entry per stage that ran, in order:
  name (str), status ("finished" or "failed"), seconds (float), peak_rss_mb (float, the process peak
  resident memory at the end of the stage, 0.0 if the OS does not report it; it never decreases, so a stage shows the highest value up to
  it), counts (object, the row counts the stage returned), files (list of {path, rows, columns, bytes}
  for every file the stage created or changed under data/processed, reports and outputs; path is
  relative to out_root, rows and columns are null for JSON files).
- metrics (object or null): headline numbers of the model run, read from
  outputs/runs/<run_tag>/settings.json and outputs/submission.csv: WAPE_backtest, WAPE_holdout,
  bias_backtest, bias_holdout (pooled backtest folds and holdout fold, rounded final forecast),
  snaive_backtest, rounds (chosen on the backtest), final_rounds, n_features (model features),
  units_P10, units_P50, units_P90 (sum of the quantile file), holdout_below_P10, holdout_below_P90,
  lgb_fits, submission_rows.
- metrics_from_previous_run (bool): true if run_tag and metrics were carried over from the previous manifest.
- metrics_mode (str or null): "full" or "fast", the mode of the run that produced run_tag and metrics. It equals
  mode when the model stage ran in this call and is carried over otherwise (it can differ from mode).
- metrics_finished (str or null): finish time of the model run that produced the metrics, from
  "finished" in outputs/runs/<run_tag>/settings.json (local time, "YYYY-MM-DD HH:MM:SS").
- pointers (object): paths relative to out_root: data_quality_json, data_quality_checks_csv, run_log,
  run_folder (null without a run tag), submission, forecast_quantiles, backtest_predictions,
  reports_modeling.
"""
import datetime as _dt
import importlib
import platform
import subprocess
import time

import pandas as pd

from . import io
from .config import ROOT
from .quality import _table_shape, to_jsonable

SCHEMA_VERSION = 1
SCANNED = ["data/processed", "reports", "outputs"]
METRIC_KEYS = ["WAPE_backtest", "WAPE_holdout", "bias_backtest", "bias_holdout", "snaive_backtest", "units_P10", "units_P50",
               "units_P90", "holdout_below_P10", "holdout_below_P90", "lgb_fits"]


def now_iso():
    return _dt.datetime.now().replace(microsecond=0).isoformat()


def git_commit(root=ROOT):
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return (out.stdout.strip() or None) if out.returncode == 0 else None


def git_dirty(root=ROOT):
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(out.stdout.strip()) if out.returncode == 0 else None


def run_finished(paths, run_tag):
    """The "finished" time in outputs/runs/<run_tag>/settings.json, or None."""
    settings = paths.runs / run_tag / "settings.json" if run_tag else None
    if settings is None or not settings.exists():
        return None
    try:
        return io.read_json(settings).get("finished")
    except (ValueError, OSError):
        return None


def versions():
    out = {"python": platform.python_version()}
    for name in ["numpy", "pandas", "pyarrow", "lightgbm"]:
        try:
            out[name] = importlib.import_module(name).__version__
        except ImportError:
            out[name] = None
    return out


def snapshot(out_root):
    """{relative path: (mtime_ns, size)} of every file under the scanned output folders."""
    snap = {}
    for folder in SCANNED:
        base = out_root / folder
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if p.is_file():
                st = p.stat()
                snap[p.relative_to(out_root).as_posix()] = (st.st_mtime_ns, st.st_size)
    return snap


def changed_files(before, after, out_root, exclude=()):
    """Files created or changed between two snapshots, with rows, columns and bytes."""
    files = []
    for rel in sorted(after):
        if rel in exclude or before.get(rel) == after[rel]:
            continue
        path = out_root / rel
        rows = cols = None
        if path.suffix in (".csv", ".parquet"):
            try:
                rows, cols = _table_shape(path)
            except (ValueError, OSError, pd.errors.ParserError):
                rows = cols = None
        files.append({"path": rel, "rows": None if rows is None else int(rows), "columns": None if cols is None else int(cols),
                      "bytes": int(after[rel][1])})
    return files


def model_metrics(paths, run_tag):
    """Headline metrics of a finished model run from its settings.json and the published submission."""
    if not run_tag:
        return None
    settings = paths.runs / run_tag / "settings.json"
    if not settings.exists():
        return None
    st = io.read_json(settings)
    m, chosen = st.get("metrics", {}), st.get("chosen", {})
    out = {k: m.get(k) for k in METRIC_KEYS}
    out["rounds"] = chosen.get("rounds")
    out["final_rounds"] = chosen.get("final_rounds")
    out["n_features"] = len(chosen.get("features", [])) if chosen.get("features") is not None else None
    sub = paths.outputs / "submission.csv"
    if not sub.exists():
        sub = paths.runs / run_tag / "submission.csv"
    out["submission_rows"] = int(_table_shape(sub)[0]) if sub.exists() else None
    return out


def pointers(paths, run_tag):
    rel = lambda p: p.relative_to(paths.out_root).as_posix()
    return {"data_quality_json": rel(paths.data_quality_json), "data_quality_checks_csv": rel(paths.data_quality_checks_csv),
            "run_log": rel(paths.runs / "run_log.csv"), "run_folder": rel(paths.runs / run_tag) if run_tag else None,
            "submission": rel(paths.outputs / "submission.csv"), "forecast_quantiles": rel(paths.outputs / "forecast_quantiles.csv"),
            "backtest_predictions": rel(paths.data_processed / "backtest_predictions.parquet"),
            "reports_modeling": rel(paths.reports_modeling)}


class Recorder:
    """Collects per-stage timings, memory and written files during a run, then writes the manifest."""

    def __init__(self, paths, stages, mode):
        self.paths, self.stages_requested, self.mode = paths, list(stages), mode
        self.started, self.t0 = now_iso(), time.time()
        self.stages = []
        self.run_tag = None
        self.exclude = {pointers(paths, None)["data_quality_json"], pointers(paths, None)["data_quality_checks_csv"],
                        paths.manifest_json.relative_to(paths.out_root).as_posix()}
        self._snap = None

    def start_stage(self):
        self._snap = snapshot(self.paths.out_root)
        self._t = time.time()

    def end_stage(self, name, counts, peak_rss_mb, status="finished"):
        files = changed_files(self._snap or {}, snapshot(self.paths.out_root), self.paths.out_root, self.exclude)
        counts = dict(counts or {})
        if name == "model" and counts.get("run_id"):
            self.run_tag = counts["run_id"]
        self.stages.append({"name": name, "status": status, "seconds": round(time.time() - self._t, 1),
                            "peak_rss_mb": round(float(peak_rss_mb), 1), "counts": counts, "files": files})

    def build(self, status="finished", error=None):
        paths = self.paths
        previous = {}
        if paths.manifest_json.exists():
            try:
                previous = io.read_json(paths.manifest_json)
            except (ValueError, OSError):
                previous = {}
        run_tag, from_previous = self.run_tag, False
        if run_tag is None and "model" not in [s["name"] for s in self.stages]:
            run_tag, from_previous = previous.get("run_tag"), previous.get("run_tag") is not None
        metrics = model_metrics(paths, run_tag)
        if metrics is None and from_previous:
            metrics = previous.get("metrics")
        if run_tag is None:
            metrics_mode = None
        elif from_previous:
            # older manifests have no metrics_mode; their mode is right only if their own model stage ran
            metrics_mode = previous.get("metrics_mode", None if previous.get("metrics_from_previous_run") else previous.get("mode"))
        else:
            metrics_mode = self.mode
        metrics_finished = run_finished(paths, run_tag) or (previous.get("metrics_finished") if from_previous else None)
        return to_jsonable({
            "schema_version": SCHEMA_VERSION, "status": status, "error": error, "mode": self.mode, "run_tag": run_tag,
            "started": self.started, "finished": now_iso(), "seconds": round(time.time() - self.t0, 1),
            "git_commit": git_commit(), "git_dirty": git_dirty(), "versions": versions(), "out_root": str(paths.out_root), "raw_dir": str(paths.raw_dir),
            "inputs_root": str(paths.inputs_root) if paths.inputs_root else None,
            "stages_requested": self.stages_requested, "stages": self.stages, "metrics": metrics,
            "metrics_from_previous_run": from_previous, "metrics_mode": metrics_mode,
            "metrics_finished": metrics_finished, "pointers": pointers(paths, run_tag),
        })

    def write(self, status="finished", error=None):
        manifest = self.build(status, error)
        io.write_json(manifest, self.paths.manifest_json)
        return manifest
