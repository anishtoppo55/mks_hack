"""Command line interface.

    python -m celeris_forecast run [--stages clean,eda,features,model | --from STAGE --to STAGE]
                                   [--mode full|fast] [--out-root DIR] [--raw-dir DIR] [--inputs-root DIR]
                                   [--config PATH] [--run-tag TAG]
    python -m celeris_forecast quality [--out-root DIR] [--raw-dir DIR]

Stages always run in pipeline order. The data-quality report is written right after the clean
stage and refreshed at the end of the run (also when a stage fails, before the error is raised).
A stage that raises anything adds a failed check "pipeline: stage <name> finished" to the checks of
that stage, so the report never says pass after a failed run, and the check stays until that stage
runs again (like a failed recorded check). outputs/pipeline_manifest.json is written at the end
of every run (see manifest.py).

Upstream tables are read from out_root when the stage that writes them ran earlier in the same call,
and from --inputs-root otherwise (config.Paths.upstream).

--mode fast with the model stage is refused when --out-root is the workspace root, because the model
stage publishes outputs/submission.csv, forecast_quantiles.csv, reports/modeling and
backtest_predictions.parquet, and a fast model must not replace the published run.
"""
import argparse
import dataclasses
import gc
import importlib
import sys
import time

from . import manifest, quality
from .config import ROOT, STAGES, Paths


def _stage_module(name):
    return importlib.import_module(f"{__package__}.{name}")


def resolve_stages(stages=None, start=None, end=None):
    """Return the stages to run, in pipeline order."""
    if stages and (start or end):
        raise ValueError("use either --stages or --from/--to, not both")
    if stages:
        names = [s.strip() for s in stages.split(",") if s.strip()]
        unknown = [s for s in names if s not in STAGES]
        if unknown:
            raise ValueError(f"unknown stage(s) {unknown}; choose from {STAGES}")
        return [s for s in STAGES if s in names]
    for s in (start, end):
        if s and s not in STAGES:
            raise ValueError(f"unknown stage {s!r}; choose from {STAGES}")
    i = STAGES.index(start) if start else 0
    j = STAGES.index(end) if end else len(STAGES) - 1
    if i > j:
        raise ValueError(f"--from {start} comes after --to {end}")
    return STAGES[i:j + 1]


def check_run_allowed(paths, stages, mode):
    """Raise ValueError for a fast model run that would publish into the workspace."""
    if mode == "fast" and "model" in stages and paths.out_root.resolve() == ROOT.resolve():
        raise ValueError("--mode fast with the model stage would overwrite the published submission in the workspace; "
                         "pass --out-root (for example /tmp/celeris_fast) or use `npm run pipeline-fast` "
                         "(or make pipeline-fast)")


def failure_check(stage, exc):
    """Failed check record for a stage that raised, kept with the checks of that stage."""
    return {"stage": stage, "name": f"pipeline: stage {stage} finished", "passed": False,
            "observed": f"{type(exc).__name__}: {exc}"[:500], "expected": "finished", "detail": "the stage raised an error"}


def _peak_rss_windows_bytes():
    """PeakWorkingSetSize of this process in bytes, read through psapi GetProcessMemoryInfo."""
    import ctypes
    from ctypes import wintypes

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.WinDLL("kernel32")
    psapi = ctypes.WinDLL("psapi")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise OSError("GetProcessMemoryInfo failed")
    return counters.PeakWorkingSetSize


def peak_rss_mb():
    """Peak resident memory of this process in MB, or 0.0 when it cannot be measured.

    Linux reports ru_maxrss in KB and macOS in bytes; Windows has no `resource` module, so the peak
    working set is read through ctypes.
    """
    try:
        if sys.platform == "win32":
            return _peak_rss_windows_bytes() / (1024 * 1024)
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024
    except Exception:
        return 0.0


def log(msg):
    print(msg, flush=True)


def run_pipeline(paths, stages, mode="full", model_options=None):
    """Run the stages in order. Returns {stage: counts}. Raises quality.CheckFailed on a failed check.

    model_options: keyword arguments for model.run (config, run_tag); mode is passed to the model stage.
    The data-quality report and outputs/pipeline_manifest.json are written at the end, also after a failure.
    """
    check_run_allowed(paths, stages, mode)
    stage_checks, results = {}, {}
    t_all = time.time()
    current = paths
    recorder = manifest.Recorder(paths, stages, mode)
    status, error, name = "failed", None, None
    try:
        for name in stages:
            t0 = time.time()
            checks = quality.Checks(name)
            stage_checks[name] = checks.items
            kwargs = {"mode": mode, **(model_options or {})} if name == "model" else {}
            recorder.start_stage()
            try:
                results[name] = _stage_module(name).run(current, checks=checks, **kwargs)
            except BaseException:
                recorder.end_stage(name, {}, peak_rss_mb(), status="failed")
                raise
            gc.collect()
            recorder.end_stage(name, results[name], peak_rss_mb())
            log(f"[{name}] done in {time.time() - t0:.1f}s | peak RSS {peak_rss_mb():.0f} MB | "
                f"{len(checks.items)} checks passed | "
                + ", ".join(f"{k} {v:,}" if isinstance(v, int) else f"{k} {v}" for k, v in results[name].items()))
            # later stages read the tables of this stage from out_root
            current = dataclasses.replace(current, produced=current.produced | {name})
            if name == "clean":
                quality.run(paths, stage_checks, mode)
        status = "finished"
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        if name is not None:
            # under the crashed stage's key: carried over until that stage runs again
            stage_checks.setdefault(name, []).append(failure_check(name, exc))
        raise
    finally:
        t0 = time.time()
        report = quality.run(paths, stage_checks, mode)
        log(f"[quality] {report['status']} | {report['counts']['passed']}/{report['counts']['checks']} checks passed | "
            f"{time.time() - t0:.1f}s | {paths.data_quality_json}")
        recorder.write(status, error)
        log(f"[manifest] {status} | {paths.manifest_json}")
    log(f"[pipeline] {','.join(stages)} finished in {time.time() - t_all:.1f}s | peak RSS {peak_rss_mb():.0f} MB")
    return results


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m celeris_forecast", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--out-root", help="output root for data/processed, reports and outputs (default: workspace root)")
        p.add_argument("--raw-dir", help="folder with the raw CSVs (default: <root>/student_data)")

    run = sub.add_parser("run", help="run pipeline stages")
    run.add_argument("--stages", help=f"comma-separated stages from {STAGES}")
    run.add_argument("--from", dest="start", help="first stage")
    run.add_argument("--to", dest="end", help="last stage")
    run.add_argument("--mode", choices=["full", "fast"], default="full", help="full or fast (fast only affects the model stage)")
    run.add_argument("--inputs-root", help="read upstream tables not produced in this run from this root")
    run.add_argument("--config", help="model config JSON (default: celeris_forecast/configs/r5_level.json)")
    run.add_argument("--run-tag", help="run id of the model stage (default: RUN_TAG of the config, plus _fast in fast mode)")
    common(run)

    q = sub.add_parser("quality", help="rebuild reports/data_quality.json from the files under --out-root")
    q.add_argument("--mode", choices=["full", "fast"], default="full")
    common(q)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "run":
        paths = Paths.build(args.raw_dir, args.out_root, args.inputs_root)
        try:
            stages = resolve_stages(args.stages, args.start, args.end)
            check_run_allowed(paths, stages, args.mode)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        log(f"[pipeline] stages {stages} | mode {args.mode} | out_root {paths.out_root} | raw_dir {paths.raw_dir}"
            + (f" | inputs_root {paths.inputs_root}" if paths.inputs_root else ""))
        try:
            run_pipeline(paths, stages, args.mode, {"config": args.config, "run_tag": args.run_tag})
        except quality.CheckFailed as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        return 0
    paths = Paths.build(args.raw_dir, args.out_root)
    report = quality.run(paths, None, args.mode)
    log(f"[quality] {report['status']} | {report['counts']['passed']}/{report['counts']['checks']} checks passed | "
        f"{paths.data_quality_json}")
    return 0 if report["status"] == "pass" else 1
