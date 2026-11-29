"""The npm task runner: package.json scripts and scripts/run.mjs (needs Node.js, skipped without it)."""
import json
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / "scripts" / "run.mjs"
NODE = os.environ.get("NODE") or shutil.which("node")
TARGETS = ["setup", "pipeline", "pipeline-fast", "quality", "test", "test-slow", "test-dashboard", "dashboard"]

needs_node = pytest.mark.skipif(NODE is None, reason="Node.js (node) is not installed")


def _env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ("OUT", "QUALITY_ROOT", "PORT", "ADDRESS", "DASHBOARD_ROOT",
                                                             "CELERIS_RUN_DRY", "CELERIS_PYTHON", "CELERIS_NO_DOWNLOAD")}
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
    assert win == [["py", "-3.10"], ["python"], ["py"]]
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
    # The probe lives inside the repo: pytest picks its rootdir from the common ancestor of the given paths, so a
    # probe in tmp_path on another drive (Windows C: while the repo is on D:) makes pytest scan the whole drive.
    probe_dir = ROOT / f"_npm_probe_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    try:
        probe_dir.mkdir()
        probe = probe_dir / "test_probe_env.py"
        probe.write_text("import os\n\n"
                         "def test_no_pythonpath():\n    assert 'PYTHONPATH' not in os.environ\n\n"
                         "def test_rootdir_is_repo(pytestconfig):\n"
                         f"    assert os.path.samefile(pytestconfig.rootpath, {str(ROOT)!r}), pytestconfig.rootpath\n",
                         encoding="utf-8")
        res = _run("test", "-p", "no:cacheprovider", str(probe), env=_env(PYTHONPATH=str(tmp_path / "shadow")))
        assert res.returncode == 0, res.stdout + res.stderr
        assert "2 passed" in res.stdout
    finally:
        shutil.rmtree(probe_dir, ignore_errors=True)
    res = _run("test", "-p", "no:cacheprovider", "tests/does_not_exist.py")
    assert res.returncode == 4


# --- setup: Python 3.10 for .venv/, downloaded through uv when no 3.10 is installed ---

posix_only = pytest.mark.skipif(os.name == "nt", reason="the fake interpreters are POSIX shell scripts")

# Fake interpreter: prints its version, makes a venv that is a copy of itself, and runs a fake pip that fails for
# `pip install uv==...` (like a machine without internet access) and succeeds for requirements.txt.
FAKE_PYTHON = """#!/bin/sh
if [ "$1" = "-c" ]; then echo {version}; exit 0; fi
if [ "$1" = "-m" ] && [ "$2" = "venv" ]; then
  /bin/mkdir -p "$3/bin" && /bin/cp "$0" "$3/bin/python" && : > "$3/pyvenv.cfg"; exit $?
fi
if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then
  case "$*" in *uv==*) echo "fake pip: no network" >&2; exit 1;; esac
  echo "fake pip $*"; exit 0
fi
exit 3
"""

# Fake uv on PATH: `uv venv --python 3.10 --seed .venv` makes a .venv whose python reports 3.10.
FAKE_UV = """#!/bin/sh
if [ "$1" = "--version" ]; then echo "uv 0.0.0"; exit 0; fi
if [ "$1 $2 $3 $4 $5" = "venv --python 3.10 --seed .venv" ]; then
  /bin/mkdir -p .venv/bin && /bin/cp "{py310}" .venv/bin/python && : > .venv/pyvenv.cfg; exit $?
fi
exit 5
"""


def _node_eval(expr):
    script = "import * as r from " + json.dumps(RUNNER.as_uri()) + f"; console.log(JSON.stringify({expr}));"
    out = subprocess.run([NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def _write_exe(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)
    return path


def _sandbox(tmp_path, pythons=(), uv=False):
    """Copy of the runner in tmp_path/proj with PATH holding only the fake interpreters named in pythons."""
    proj = tmp_path / "proj"
    (proj / "scripts").mkdir(parents=True)
    runner = proj / "scripts" / "run.mjs"
    shutil.copy(RUNNER, runner)
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    for name, version in pythons:
        _write_exe(bin_ / name, FAKE_PYTHON.format(version=version))
    if uv:
        py310 = _write_exe(tmp_path / "py310" / "python", FAKE_PYTHON.format(version="3.10"))
        _write_exe(bin_ / "uv", FAKE_UV.format(py310=py310))
    return proj, runner, _env(PATH=str(bin_))


def _probes(*pairs):
    return json.dumps([{"candidate": c, "version": v} for c, v in pairs])


@needs_node
def test_plan_prefers_310_and_downloads_otherwise():
    plan = _node_eval("r.planSetup({probes: " + _probes((["py", "-3.10"], None), (["python"], "3.12"), (["py"], "3.10"))
                      + ", env: {}})")
    assert plan["action"] == "venv" and plan["base"] == ["py"] and plan["version"] == "3.10" and plan["warning"] is None
    only313 = _probes((["python3.10"], None), (["python3"], "3.13"), (["python"], "3.13"))
    plan = _node_eval("r.planSetup({probes: " + only313 + ", env: {}})")
    assert plan["action"] == "uv-bootstrap" and plan["base"] == ["python3"] and plan["version"] == "3.13"
    assert _node_eval("r.planSetup({probes: " + only313 + ", env: {}, uvOnPath: true})")["action"] == "uv"
    plan = _node_eval("r.planSetup({probes: " + only313 + ", env: {}, noDownload: true})")
    assert plan["action"] == "venv" and plan["base"] == ["python3"] and "--no-download" in plan["warning"]
    nothing = _probes((["python3.10"], None), (["python3"], None), (["python"], None))
    plan = _node_eval("r.planSetup({probes: " + nothing + ", env: {}})")
    assert plan["action"] == "error" and "No Python interpreter found" in plan["error"]
    assert _node_eval("r.planSetup({probes: " + nothing + ", env: {}, uvOnPath: true})")["action"] == "uv"


@needs_node
def test_plan_honours_celeris_python():
    plan = _node_eval("r.planSetup({probes: " + _probes((["/opt/py312/python"], "3.12"))
                      + ", env: {CELERIS_PYTHON: '/opt/py312/python'}, uvOnPath: true})")
    assert plan["action"] == "venv" and plan["base"] == ["/opt/py312/python"]
    assert "CELERIS_PYTHON is Python 3.12" in plan["warning"]
    plan = _node_eval("r.planSetup({probes: " + _probes((["/nope"], None)) + ", env: {CELERIS_PYTHON: '/nope'}})")
    assert plan["action"] == "error" and "CELERIS_PYTHON=/nope" in plan["error"]


@needs_node
@pytest.mark.parametrize("platform, tail", [("linux", ("bin", "uv")), ("win32", ("Scripts", "uv.exe"))])
def test_uv_steps_pin_the_uv_version(platform, tail):
    version = _node_eval("r.UV_VERSION")
    assert re.fullmatch(r"\d+\.\d+\.\d+", version)
    assert _node_eval("r.PYTHON_VERSION") == "3.10"
    steps = _node_eval(f"r.uvSteps({{action: 'uv-bootstrap', base: ['py', '-3.12']}}, 'root', '{platform}')")
    assert steps[0] == {"cmd": "py", "args": ["-3.12", "-m", "venv", str(Path("root") / ".uv-bootstrap")]}
    assert steps[1]["args"][-1] == f"uv=={version}" and steps[1]["args"][:3] == ["-m", "pip", "install"]
    assert Path(steps[2]["cmd"]).parts == ("root", ".uv-bootstrap", *tail)
    assert steps[2]["args"] == ["venv", "--python", "3.10", "--seed", ".venv"]
    assert _node_eval("r.uvSteps({action: 'uv', base: null}, 'root')") == [
        {"cmd": "uv", "args": ["venv", "--python", "3.10", "--seed", ".venv"]}]
    assert _node_eval("r.uvSteps({action: 'venv', base: ['python3']}, 'root')") == []


@needs_node
def test_setup_flags_parsing():
    parsed = _node_eval("r.parseOptions('setup', ['--recreate', '--no-download'], {})")
    assert parsed == {"values": {"--recreate": True, "--no-download": True}, "extra": []}
    assert _node_eval("r.parseOptions('setup', [], {CELERIS_NO_DOWNLOAD: '1'})")["values"] == {
        "--recreate": False, "--no-download": True}
    res = _run("--dry-run", "setup", "--recreate=yes")
    assert res.returncode == 2 and "takes no value" in res.stderr
    res = _run("--dry-run", "setup", "--bogus")
    assert res.returncode == 2 and "setup takes only --recreate and --no-download" in res.stderr


@needs_node
@posix_only
def test_setup_dry_run_plans(tmp_path):
    proj, runner, env = _sandbox(tmp_path, pythons=[("python3", "3.13")])
    dry = json.loads(_run("--dry-run", "setup", runner=runner, cwd=proj, env=env).stdout)
    assert dry["venv_exists"] is False and dry["steps"][0]["args"] == ["-m", "venv", ".venv"]
    assert dry["download_enabled"] is True and dry["python_version"] == "3.10" and dry["recreate"] is False
    assert dry["plan"]["action"] == "uv-bootstrap" and dry["plan"]["base"] == ["python3"]
    assert dry["uv_steps"][1]["args"][-1] == "uv==" + dry["uv_version"]
    for extra_env, args in (({"CELERIS_NO_DOWNLOAD": "1"}, []), ({}, ["--no-download"])):
        dry = json.loads(_run("--dry-run", "setup", *args, runner=runner, cwd=proj, env={**env, **extra_env}).stdout)
        assert dry["download_enabled"] is False and dry["plan"]["action"] == "venv" and dry["uv_steps"] == []
    win = json.loads(_run("--dry-run", "--platform", "win32", "setup", runner=runner, cwd=proj, env=env).stdout)
    assert [p["candidate"] for p in win["probes"]] == [["py", "-3.10"], ["python"], ["py"]]


@needs_node
@posix_only
def test_setup_without_download_falls_back_with_warning(tmp_path):
    proj, runner, env = _sandbox(tmp_path, pythons=[("python3", "3.13")])
    res = _run("setup", "--no-download", runner=runner, cwd=proj, env=env)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "Downloads are off" in res.stderr and "(Python 3.13)" in res.stdout
    assert "fake pip -m pip install -r requirements.txt" in res.stdout
    assert (proj / ".venv" / "bin" / "python").exists()


@needs_node
@posix_only
def test_setup_uv_bootstrap_failure_falls_back(tmp_path):
    proj, runner, env = _sandbox(tmp_path, pythons=[("python3", "3.13")])
    res = _run("setup", runner=runner, cwd=proj, env=env)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "through uv" in res.stdout and "fake pip: no network" in res.stderr
    assert "uv could not create .venv/ with Python 3.10" in res.stderr
    assert f".venv/ uses {proj / '.venv' / 'bin' / 'python'} (Python 3.13)" in res.stdout
    assert not (proj / ".uv-bootstrap").exists()


@needs_node
@posix_only
def test_setup_uses_uv_on_path(tmp_path):
    proj, runner, env = _sandbox(tmp_path, pythons=[("python3", "3.12")], uv=True)
    res = _run("setup", runner=runner, cwd=proj, env=env)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "(found on PATH)" in res.stdout and "(Python 3.10)" in res.stdout and "Warning" not in res.stderr


@needs_node
@posix_only
def test_setup_existing_venv_version_warning_and_recreate(tmp_path):
    proj, runner, env = _sandbox(tmp_path, pythons=[("python3.10", "3.10")])
    _write_exe(proj / ".venv" / "bin" / "python", FAKE_PYTHON.format(version="3.12"))
    (proj / ".venv" / "pyvenv.cfg").write_text("", encoding="utf-8")
    (proj / ".venv" / "marker").write_text("old", encoding="utf-8")
    res = _run("setup", runner=runner, cwd=proj, env=env)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "(Python 3.12)" in res.stdout and "npm run setup -- --recreate" in res.stderr
    assert json.loads(_run("--dry-run", "setup", runner=runner, cwd=proj, env=env).stdout)["venv_version"] == "3.12"
    res = _run("setup", "--recreate", runner=runner, cwd=proj, env=env)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "Moved" in res.stdout and "(Python 3.10)" in res.stdout and "Warning" not in res.stderr
    assert not (proj / ".venv" / "marker").exists() and not (proj / ".venv-recreate-old").exists()


@needs_node
@posix_only
def test_setup_recreate_offline_keeps_the_310_venv(tmp_path):
    # Only a 3.13 on PATH and pip cannot install uv: --recreate must not swap the working 3.10 .venv/ for a 3.13 one.
    proj, runner, env = _sandbox(tmp_path, pythons=[("python3", "3.13")])
    _write_exe(proj / ".venv" / "bin" / "python", FAKE_PYTHON.format(version="3.10"))
    (proj / ".venv" / "pyvenv.cfg").write_text("", encoding="utf-8")
    (proj / ".venv" / "marker").write_text("old", encoding="utf-8")
    res = _run("setup", "--recreate", runner=runner, cwd=proj, env=env)
    assert res.returncode == 1, res.stdout + res.stderr
    assert "uv could not create .venv/ with Python 3.10" in res.stderr
    assert "previous .venv/ (Python 3.10) was put back" in res.stderr and "Falling back" not in res.stderr
    assert (proj / ".venv" / "marker").read_text(encoding="utf-8") == "old"
    assert "requirements.txt" not in res.stdout
    assert not (proj / ".venv-recreate-old").exists() and not (proj / ".uv-bootstrap").exists()
    # A backup left by an interrupted run is never overwritten.
    (proj / ".venv-recreate-old").mkdir()
    res = _run("setup", "--recreate", runner=runner, cwd=proj, env=env)
    assert res.returncode == 1 and "left from an earlier" in res.stderr
    assert (proj / ".venv" / "marker").exists()


@needs_node
@posix_only
def test_setup_fails_without_any_python(tmp_path):
    proj, runner, env = _sandbox(tmp_path)
    res = _run("setup", runner=runner, cwd=proj, env=env)
    assert res.returncode == 1 and "No Python interpreter found" in res.stderr and "install uv" in res.stderr
    assert not (proj / ".venv").exists()
