"""Fast tests of cli.run_pipeline and cli.main with stub stage modules (no real data, writes only under tmp_path)."""
import json
import types

import pandas as pd
import pytest

from celeris_forecast import cli, quality
from celeris_forecast.config import ROOT, Paths


def _write_clean_monthly(paths):
    """A tiny clean_monthly that passes the generic quality checks."""
    paths.data_processed.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"Date": pd.to_datetime(["2019-01-01", "2026-10-01"]), "SKU_ID": ["A", "A"], "Region": ["Europe", "Europe"],
                  "Units_Demand": [1.0, 2.0]}).to_parquet(paths.data_processed / "clean_monthly.parquet")


@pytest.fixture
def stubs(monkeypatch):
    """Register stub stage modules. Each stub records the Paths and kwargs it was called with."""
    calls, behaviour = {}, {}

    def make(name):
        def run(paths, checks, **kwargs):
            calls[name] = {"paths": paths, "kwargs": kwargs}
            action = behaviour.get(name)
            if name == "clean":
                _write_clean_monthly(paths)
            checks.check(f"{name}: stub ran", True)
            if action == "raise":
                raise RuntimeError(f"{name} exploded")
            if action == "fail_check":
                checks.check(f"{name}: stub check", False, 1, 0)
            return {"rows": 1}
        return types.SimpleNamespace(run=run)

    modules = {n: make(n) for n in ["clean", "eda", "features", "model"]}
    monkeypatch.setattr(cli, "_stage_module", lambda name: modules[name])
    return calls, behaviour


def _paths(tmp_path, inputs_root=None):
    return Paths.build(raw_dir=tmp_path / "raw", out_root=tmp_path / "out", inputs_root=inputs_root)


def _report(paths):
    return json.loads(paths.data_quality_json.read_text(encoding="utf-8"))


def _manifest(paths):
    return json.loads(paths.manifest_json.read_text(encoding="utf-8"))


def test_inputs_root_applies_to_tables_whose_stage_did_not_run(tmp_path, stubs):
    calls, _ = stubs
    paths = _paths(tmp_path, inputs_root=tmp_path / "in")
    cli.run_pipeline(paths, ["eda", "features"])
    eda, feat = calls["eda"]["paths"], calls["features"]["paths"]
    # clean did not run: both stages read the cleaned tables from --inputs-root
    assert eda.upstream("data/processed/clean_monthly.parquet") == tmp_path / "in" / "data/processed/clean_monthly.parquet"
    assert feat.upstream("data/processed/clean_monthly.parquet") == tmp_path / "in" / "data/processed/clean_monthly.parquet"
    # eda ran before features: features reads the EDA tables this run wrote
    assert feat.upstream("data/processed/series_profile.parquet") == tmp_path / "out" / "data/processed/series_profile.parquet"
    assert feat.upstream("reports/eda/launch_curves.csv") == tmp_path / "out" / "reports/eda/launch_curves.csv"


def test_full_run_reads_its_own_outputs(tmp_path, stubs):
    calls, _ = stubs
    paths = _paths(tmp_path, inputs_root=tmp_path / "in")
    cli.run_pipeline(paths, ["clean", "eda", "features", "model"])
    model = calls["model"]["paths"]
    for rel in ["data/processed/clean_monthly.parquet", "data/processed/features_train.parquet",
                "reports/features/feature_dictionary.csv", "reports/eda/launch_curves.csv"]:
        assert model.upstream(rel) == tmp_path / "out" / rel


def test_model_stage_gets_mode_and_options(tmp_path, stubs):
    calls, _ = stubs
    cli.run_pipeline(_paths(tmp_path), ["model"], "fast", {"config": "c.json", "run_tag": "t"})
    assert calls["model"]["kwargs"] == {"mode": "fast", "config": "c.json", "run_tag": "t"}


def test_successful_run_passes_and_writes_manifest(tmp_path, stubs):
    paths = _paths(tmp_path)
    cli.run_pipeline(paths, ["clean", "eda"])
    report = _report(paths)
    assert report["status"] == "pass" and not quality.validate_report(report)
    assert not [c for c in report["checks"] if c["name"].startswith("pipeline:")]
    man = _manifest(paths)
    assert man["status"] == "finished" and [s["status"] for s in man["stages"]] == ["finished", "finished"]


def test_crash_fails_the_report_and_manifest(tmp_path, stubs):
    _, behaviour = stubs
    paths = _paths(tmp_path)
    behaviour["eda"] = "raise"
    with pytest.raises(RuntimeError, match="eda exploded"):
        cli.run_pipeline(paths, ["clean", "eda", "features"])
    report = _report(paths)
    assert report["status"] == "fail" and not quality.validate_report(report)
    failed = [c for c in report["checks"] if not c["passed"]]
    assert [(c["stage"], c["name"]) for c in failed] == [("eda", "pipeline: stage eda finished")]
    assert "RuntimeError: eda exploded" in failed[0]["observed"]
    man = _manifest(paths)
    assert man["status"] == "failed" and "eda exploded" in man["error"]
    assert [(s["name"], s["status"]) for s in man["stages"]] == [("clean", "finished"), ("eda", "failed")]

    # rebuilding the report alone keeps the failure; the next successful run clears it
    assert quality.run(paths, None)["status"] == "fail"
    behaviour.pop("eda")
    cli.run_pipeline(paths, ["eda"])
    report = _report(paths)
    assert report["status"] == "pass"
    assert {c["stage"] for c in report["checks"]} == {"clean", "eda", "quality"}


def test_crash_check_survives_runs_of_other_stages(tmp_path, stubs):
    _, behaviour = stubs
    paths = _paths(tmp_path)
    cli.run_pipeline(paths, ["clean", "eda", "features", "model"])
    behaviour["features"] = "raise"
    with pytest.raises(RuntimeError, match="features exploded"):
        cli.run_pipeline(paths, ["clean", "eda", "features", "model"])
    behaviour.pop("features")
    # a later run of another stage must not turn the report green while features is broken
    cli.run_pipeline(paths, ["model"])
    report = _report(paths)
    assert report["status"] == "fail" and not quality.validate_report(report)
    failed = [(c["stage"], c["name"]) for c in report["checks"] if not c["passed"]]
    assert failed == [("features", "pipeline: stage features finished")]
    # rerunning the crashed stage clears it
    cli.run_pipeline(paths, ["features"])
    assert _report(paths)["status"] == "pass"


def test_legacy_pipeline_stage_check_is_dropped_by_the_next_run(tmp_path, stubs):
    paths = _paths(tmp_path)
    cli.run_pipeline(paths, ["clean"])
    report = _report(paths)
    report["checks"].append({"stage": "pipeline", "name": "pipeline: stage eda finished", "passed": False,
                             "observed": "RuntimeError: old", "expected": "finished", "detail": ""})
    paths.data_quality_json.write_text(json.dumps(report), encoding="utf-8")
    cli.run_pipeline(paths, ["eda"])
    assert _report(paths)["status"] == "pass"


def test_failed_check_is_reported_with_the_pipeline_check(tmp_path, stubs):
    _, behaviour = stubs
    paths = _paths(tmp_path)
    behaviour["clean"] = "fail_check"
    with pytest.raises(quality.CheckFailed):
        cli.run_pipeline(paths, ["clean"])
    failed = [(c["stage"], c["name"]) for c in _report(paths)["checks"] if not c["passed"]]
    assert ("clean", "clean: stub check") in failed and ("clean", "pipeline: stage clean finished") in failed
    assert _manifest(paths)["status"] == "failed"


def test_main_exit_codes(tmp_path, stubs, capsys):
    _, behaviour = stubs
    base = ["run", "--out-root", str(tmp_path / "out"), "--raw-dir", str(tmp_path / "raw")]
    assert cli.main(base + ["--stages", "clean"]) == 0
    behaviour["clean"] = "fail_check"
    assert cli.main(base + ["--stages", "clean"]) == 1
    assert "check failed" in capsys.readouterr().err
    assert cli.main(base[:1] + ["--stages", "clean", "--from", "eda"]) == 2


def test_fast_model_into_the_workspace_is_refused(tmp_path, stubs, capsys):
    calls, _ = stubs
    # the default out_root is the workspace root: refused before any stage runs or any file is written
    assert cli.main(["run", "--mode", "fast"]) == 2
    assert "--out-root" in capsys.readouterr().err
    assert cli.main(["run", "--mode", "fast", "--stages", "model", "--out-root", str(ROOT)]) == 2
    with pytest.raises(ValueError):
        cli.run_pipeline(Paths.build(), ["model"], "fast")
    assert calls == {}
    # fast mode is allowed when the model stage does not run, or when out_root is elsewhere
    cli.check_run_allowed(Paths.build(), ["clean", "eda"], "fast")
    cli.check_run_allowed(Paths.build(), ["model"], "full")
    assert cli.main(["run", "--mode", "fast", "--stages", "model", "--out-root", str(tmp_path / "out")]) == 0
    assert calls["model"]["kwargs"]["mode"] == "fast"
