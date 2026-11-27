"""Path resolution and argument parsing."""
import dataclasses
from pathlib import Path

import pytest

from celeris_forecast import cli
from celeris_forecast.config import ROOT, STAGES, Paths


def test_default_paths_are_workspace_folders():
    p = Paths.build()
    assert p.raw_dir == ROOT / "student_data"
    assert p.data_processed == ROOT / "data" / "processed"
    assert p.reports_eda == ROOT / "reports" / "eda"
    assert p.reports_modeling == ROOT / "reports" / "modeling"
    assert p.outputs == ROOT / "outputs"
    assert p.upstream("data/processed/clean_monthly.parquet") == p.data_processed / "clean_monthly.parquet"


def test_out_root_and_inputs_root(tmp_path):
    p = Paths.build(raw_dir=tmp_path / "raw", out_root=tmp_path / "out", inputs_root=tmp_path / "in")
    assert p.data_processed == tmp_path / "out" / "data" / "processed"
    assert p.data_quality_json == tmp_path / "out" / "reports" / "data_quality.json"
    assert p.upstream("data/processed/clean_monthly.parquet") == tmp_path / "in" / "data" / "processed" / "clean_monthly.parquet"
    assert p.upstream("reports/eda/launch_curves.csv") == tmp_path / "in" / "reports" / "eda" / "launch_curves.csv"
    assert p.raw("test.csv") == tmp_path / "raw" / "test.csv"
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.out_root = Path("/")


def test_upstream_follows_the_producer_stage(tmp_path):
    p = Paths.build(out_root=tmp_path / "out", inputs_root=tmp_path / "in")
    p = dataclasses.replace(p, produced=frozenset({"eda"}))
    assert p.upstream("data/processed/series_profile.parquet") == tmp_path / "out" / "data" / "processed" / "series_profile.parquet"
    assert p.upstream("reports/eda/macro_best_lag.csv") == tmp_path / "out" / "reports" / "eda" / "macro_best_lag.csv"
    assert p.upstream("data/processed/clean_monthly.parquet") == tmp_path / "in" / "data" / "processed" / "clean_monthly.parquet"
    with pytest.raises(KeyError):
        p.upstream("data/processed/not_a_table.parquet")


def test_relative_paths_are_resolved(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = Paths.build(out_root="x")
    assert p.out_root == tmp_path / "x" and p.out_root.is_absolute()


def test_no_module_uses_relative_parent_paths():
    for f in (ROOT / "celeris_forecast").glob("*.py"):
        assert "../" not in f.read_text(encoding="utf-8"), f.name


@pytest.mark.parametrize("stages, start, end, expected", [
    (None, None, None, STAGES),
    ("features,clean", None, None, ["clean", "features"]),
    (None, "eda", None, ["eda", "features", "model"]),
    (None, None, "eda", ["clean", "eda"]),
    (None, "eda", "eda", ["eda"]),
])
def test_resolve_stages(stages, start, end, expected):
    assert cli.resolve_stages(stages, start, end) == expected


@pytest.mark.parametrize("stages, start, end", [("clean,bogus", None, None), ("clean", "eda", None), (None, "features", "clean")])
def test_resolve_stages_errors(stages, start, end):
    with pytest.raises(ValueError):
        cli.resolve_stages(stages, start, end)


def test_parser_run_options():
    args = cli.build_parser().parse_args(["run", "--stages", "clean,eda", "--mode", "fast", "--out-root", "/tmp/x",
                                          "--raw-dir", "/tmp/raw", "--inputs-root", "/tmp/in"])
    assert (args.command, args.stages, args.mode, args.out_root, args.raw_dir, args.inputs_root) == \
        ("run", "clean,eda", "fast", "/tmp/x", "/tmp/raw", "/tmp/in")
    args = cli.build_parser().parse_args(["run", "--from", "eda", "--to", "features"])
    assert (args.start, args.end, args.mode) == ("eda", "features", "full")
    args = cli.build_parser().parse_args(["quality", "--out-root", "/tmp/x"])
    assert args.command == "quality" and args.out_root == "/tmp/x"


def test_parser_rejects_bad_mode():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["run", "--mode", "slow"])


def test_main_reports_unknown_stage(capsys, tmp_path):
    out = tmp_path / "never_used_celeris"
    assert cli.main(["run", "--stages", "nope", "--out-root", str(out)]) == 2
    assert "unknown stage" in capsys.readouterr().err
    assert not out.exists()
