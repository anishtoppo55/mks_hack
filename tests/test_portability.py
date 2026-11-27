"""Windows portability: no Unix-only imports, and LF plus UTF-8 output on every OS."""
import importlib
import os
import sys

import pandas as pd
import pytest

from celeris_forecast import cli, io


def test_cli_imports_without_resource_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "resource", None)  # what Windows looks like: import resource fails
    module = importlib.reload(cli)
    try:
        assert module.peak_rss_mb() == 0.0 or sys.platform == "win32"
    finally:
        monkeypatch.undo()
        importlib.reload(cli)


@pytest.mark.skipif(sys.platform != "linux", reason="ru_maxrss is in KB only on Linux")
def test_peak_rss_mb_matches_ru_maxrss_on_linux():
    import resource
    value = cli.peak_rss_mb()
    expected = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    assert isinstance(value, float) and value > 0
    assert abs(value - expected) <= 64  # peak memory can only grow between the two reads


def test_peak_rss_mb_falls_back_to_zero_when_windows_api_fails(monkeypatch):
    def boom():
        raise OSError("no psapi here")
    monkeypatch.setattr(cli.sys, "platform", "win32")
    monkeypatch.setattr(cli, "_peak_rss_windows_bytes", boom)
    assert cli.peak_rss_mb() == 0.0


def test_peak_rss_mb_uses_windows_bytes(monkeypatch):
    monkeypatch.setattr(cli.sys, "platform", "win32")
    monkeypatch.setattr(cli, "_peak_rss_windows_bytes", lambda: 300 * 1024 * 1024)
    assert cli.peak_rss_mb() == 300.0


def test_writers_use_lf_even_with_windows_linesep(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "linesep", "\r\n")
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    csv = io.write_csv(df, tmp_path / "t.csv").read_bytes()
    assert csv == b"a,b\n1,x\n2,y\n"
    js = io.write_json({"k": [1, 2]}, tmp_path / "t.json").read_bytes()
    assert b"\r\n" not in js and js.endswith(b"}\n")


def test_write_json_is_utf8(tmp_path):
    path = io.write_json({"name": "Zürich café"}, tmp_path / "u.json")
    assert "Zürich café".encode("utf-8") in path.read_bytes()
    assert io.read_json(path) == {"name": "Zürich café"}


def test_write_csv_is_utf8(tmp_path):
    path = io.write_csv(pd.DataFrame({"city": ["Zürich"]}), tmp_path / "u.csv")
    assert path.read_bytes() == "city\nZürich\n".encode("utf-8")
