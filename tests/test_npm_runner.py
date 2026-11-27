"""The npm task runner: package.json scripts and scripts/run.mjs (needs Node.js, skipped without it)."""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "scripts" / "run.mjs"
NODE = os.environ.get("NODE") or shutil.which("node")
TARGETS = ["setup", "pipeline", "pipeline-fast", "quality", "test", "test-slow", "test-dashboard", "dashboard"]

needs_node = pytest.mark.skipif(NODE is None, reason="Node.js (node) is not installed")


def _env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ("OUT", "QUALITY_ROOT", "PORT", "ADDRESS", "DASHBOARD_ROOT",
                                                             "CELERIS_RUN_DRY", "CELERIS_PYTHON")}
    env.update(extra)
    return env


def _run(*args, runner=RUNNER, env=None, cwd=ROOT):
    return subprocess.run([NODE, str(runner), *args], cwd=cwd, env=env or _env(), capture_output=True, text=True,
                          encoding="utf-8", timeout=120)


def _dry(*args, env=None):
    res = _run("--dry-run", *args, env=env)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


def test_package_json_scripts_call_the_runner():
    pkg = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))
    assert sorted(pkg["scripts"]) == sorted(TARGETS)
    for target, script in pkg["scripts"].items():
        assert script == f"node scripts/run.mjs {target}"
    assert "dependencies" not in pkg and "devDependencies" not in pkg
    assert pkg["private"] is True
    for name in ("tasks.py", "run.bat", "run.ps1"):
        assert not (ROOT / name).exists()


@needs_node
def test_pipeline_forwards_extra_args():
    cmd = _dry("pipeline", "--stages", "model", "--inputs-root", ".")
    assert cmd["args"] == ["-m", "celeris_forecast", "run", "--stages", "model", "--inputs-root", "."]
    assert cmd["cwd"] == str(ROOT)
    assert _dry("pipeline", "--", "--stages", "clean")["args"][-2:] == ["--stages", "clean"]


@needs_node
def test_pipeline_fast_default_and_out_option():
    default = str(Path(tempfile.gettempdir()) / "celeris_fast")
    cmd = _dry("pipeline-fast")
    assert cmd["args"] == ["-m", "celeris_forecast", "run", "--mode", "fast", "--out-root", default]
    cmd = _dry("pipeline-fast", "--out", "scratch", "--stages", "clean")
    assert cmd["args"][3:] == ["--mode", "fast", "--out-root", "scratch", "--stages", "clean"]
    assert _dry("pipeline-fast", "--out=x", "--", "--stages", "clean")["args"][6:] == ["x", "--stages", "clean"]
    assert _dry("pipeline-fast", env=_env(OUT="from_env"))["args"][6] == "from_env"
    assert _dry("pipeline-fast", "--out", "scratch")["message"] == "Fast run output folder: scratch"


@needs_node
def test_quality_root():
    assert _dry("quality")["args"] == ["-m", "celeris_forecast", "quality", "--out-root", "."]
    assert _dry("quality", "--root", "fast_run")["args"][-2:] == ["--out-root", "fast_run"]
    assert _dry("quality", env=_env(QUALITY_ROOT="q"))["args"][-1] == "q"


@needs_node
def test_test_targets():
    assert _dry("test")["args"] == ["-m", "pytest", "-q"]
    assert _dry("test", "-k", "quality")["args"] == ["-m", "pytest", "-q", "-k", "quality"]
    assert _dry("test-slow")["args"] == ["-m", "pytest", "-q", "-m", "slow"]
    assert _dry("test-dashboard")["args"] == ["-m", "pytest", "-q", "-m", "dashboard", "tests/test_dashboard_data.py",
                                              "tests/test_dashboard_app.py"]


@needs_node
def test_dashboard_options():
    cmd = _dry("dashboard")
    assert cmd["args"] == ["-m", "streamlit", "run", "dashboard/app.py", "--server.address", "localhost",
                           "--server.port", "8501", "--server.headless", "true"]
    assert cmd["env_overrides"] == {}
    cmd = _dry("dashboard", "--port", "8502", "--address", "0.0.0.0", "--root", "other")
    assert cmd["args"][4:8] == ["--server.address", "0.0.0.0", "--server.port", "8502"]
    assert cmd["env_overrides"] == {"CELERIS_DASHBOARD_ROOT": "other"}
    cmd = _dry("dashboard", env=_env(PORT="8600", ADDRESS="127.0.0.1", DASHBOARD_ROOT="r"))
    assert cmd["args"][5] == "127.0.0.1" and cmd["args"][7] == "8600"
    assert cmd["env_overrides"] == {"CELERIS_DASHBOARD_ROOT": "r"}


@needs_node
@pytest.mark.parametrize("target, args", [("dashboard", ["--server.runOnSave", "true", "--port", "8502"]),
                                          ("dashboard", ["--server.runOnSave", "true", "--address=0.0.0.0"]),
                                          ("pipeline-fast", ["--stages", "clean", "--out", "x"]),
                                          ("quality", ["--strict", "--root", "x"])])
def test_runner_option_after_extra_args_fails(target, args):
    res = _run("--dry-run", target, *args)
    assert res.returncode == 2
    assert "must come before the other arguments" in res.stderr


@needs_node
def test_runner_option_after_separator_is_forwarded():
    cmd = _dry("dashboard", "--port", "8502", "--server.runOnSave", "true", "--", "--port", "1")
    assert cmd["args"][7] == "8502" and cmd["args"][-3:] == ["--", "--port", "1"]
    cmd = _dry("dashboard", "--", "--port", "1")
    assert cmd["args"][7] == "8501" and cmd["args"][-2:] == ["--port", "1"]


@needs_node
def test_pythonpath_removed_from_child_env():
    assert _dry("test", env=_env(PYTHONPATH="/opt/ros/humble"))["env_removed"] == ["PYTHONPATH"]
    assert _dry("test", env={k: v for k, v in _env().items() if k != "PYTHONPATH"})["env_removed"] == []
    script = ("import {buildCommand} from " + json.dumps(RUNNER.as_uri()) + ";"
              "const c = buildCommand('test', [], {env: {PYTHONPATH: '/x', Path: '/bin'}});"
              "console.log(JSON.stringify(Object.keys(c.env)));")
    out = subprocess.run([NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == ["Path"]


@needs_node
@pytest.mark.parametrize("platform, tail", [("win32", (".venv", "Scripts", "python.exe")),
                                            ("linux", (".venv", "bin", "python")),
                                            ("darwin", (".venv", "bin", "python"))])
def test_venv_python_per_platform(platform, tail):
    cmd = _dry("--platform", platform, "test")
    assert Path(cmd["cmd"]).parts[-3:] == tail
    script = ("import {venvPython} from " + json.dumps(RUNNER.as_uri()) + ";"
              f"console.log(venvPython('root', '{platform}'));")
    out = subprocess.run([NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    assert Path(out.stdout.strip()).parts == ("root", *tail)


@needs_node
def test_setup_candidates():
    script = ("import {pythonCandidates} from " + json.dumps(RUNNER.as_uri()) + ";"
              "console.log(JSON.stringify([pythonCandidates('win32', {}), pythonCandidates('linux', {}),"
              " pythonCandidates('win32', {CELERIS_PYTHON: 'C:/Py310/python.exe'})]));")
    out = subprocess.run([NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    win, nix, override = json.loads(out.stdout)
    assert win == [["py", "-3.10"], ["python"]]
    assert nix == [["python3.10"], ["python3"], ["python"]]
    assert override == [["C:/Py310/python.exe"]]


@needs_node
def test_missing_venv_and_unknown_target(tmp_path):
    (tmp_path / "scripts").mkdir()
    runner = tmp_path / "scripts" / "run.mjs"
    shutil.copy(RUNNER, runner)
    for target in ("test", "pipeline", "dashboard"):
        res = _run(target, runner=runner, cwd=tmp_path)
        assert res.returncode == 1
        assert "The virtual environment is missing. Run `npm run setup` first." in res.stderr
    dry = json.loads(_run("--dry-run", "setup", runner=runner, cwd=tmp_path).stdout)
    assert dry["venv_exists"] is False and dry["steps"][0]["args"] == ["-m", "venv", ".venv"]
    res = _run("deploy")
    assert res.returncode == 2
    assert "Unknown target: deploy" in res.stderr and "pipeline-fast" in res.stderr
    assert _run().returncode == 2
    help_ = _run("--help")
    assert help_.returncode == 0 and all(t in help_.stdout for t in TARGETS)


@needs_node
def test_real_run_clears_pythonpath_and_propagates_exit_code(tmp_path):
    venv = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not venv.exists():
        pytest.skip(f"{venv} does not exist (run npm run setup)")
    probe = tmp_path / "test_probe_env.py"
    probe.write_text("import os\n\ndef test_no_pythonpath():\n    assert 'PYTHONPATH' not in os.environ\n",
                     encoding="utf-8")
    res = _run("test", "-p", "no:cacheprovider", str(probe), env=_env(PYTHONPATH=str(tmp_path / "shadow")))
    assert res.returncode == 0, res.stdout + res.stderr
    assert "1 passed" in res.stdout
    res = _run("test", "-p", "no:cacheprovider", "tests/does_not_exist.py")
    assert res.returncode == 4
