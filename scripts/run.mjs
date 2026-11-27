// Cross-platform task runner behind the npm scripts in package.json (Windows, macOS and Linux).
// Usage: node scripts/run.mjs [--dry-run] [--platform win32|linux|darwin] <target> [options] [--] [extra args]
// It mirrors the Makefile targets and calls the Python of .venv/ (.venv/Scripts/python.exe on Windows,
// .venv/bin/python elsewhere) with PYTHONPATH removed from the child environment. Node standard library only.
import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

export const TARGETS = {
  setup: "create .venv/ (Python 3.10) if missing and install requirements.txt",
  pipeline: "full run of all stages into data/processed, reports and outputs (about 20 minutes, overwrites them)",
  "pipeline-fast": "all stages with the fast model into --out DIR (default: <temp folder>/celeris_fast)",
  quality: "rebuild reports/data_quality.json from the files under --root DIR (default: the workspace)",
  test: "fast unit tests plus the dashboard tests (about 45 seconds)",
  "test-slow": "real-data integration and parity tests (several minutes, about 2 GB of memory)",
  "test-dashboard": "dashboard data and app tests on the real workspace files",
  dashboard: "start the Streamlit dashboard (--port 8501, --address localhost, --root DIR)",
};

// Runner options each target accepts before its extra arguments, with the env variable used as fallback
// (the same names as the Makefile variables).
const OPTIONS = {
  "pipeline-fast": { "--out": "OUT" },
  quality: { "--root": "QUALITY_ROOT" },
  dashboard: { "--port": "PORT", "--address": "ADDRESS", "--root": "DASHBOARD_ROOT" },
};

const REMOVED_ENV = ["PYTHONPATH"];

export function usage() {
  const width = Math.max(...Object.keys(TARGETS).map((t) => t.length));
  const lines = Object.entries(TARGETS).map(([t, d]) => `  npm run ${t.padEnd(width)}  ${d}`);
  return [
    "Usage: npm run <target> [-- options and extra arguments]",
    "   or: node scripts/run.mjs [--dry-run] <target> [options and extra arguments]",
    "",
    "Targets:",
    ...lines,
    "",
    "Examples:",
    "  npm run pipeline -- --stages model",
    "  npm run pipeline-fast -- --out my_fast_run",
    "  npm run quality -- --root my_fast_run",
    "  npm test -- -k quality",
    "  npm run dashboard -- --port 8502",
  ].join("\n");
}

export function venvPython(root, platform = process.platform) {
  return platform === "win32"
    ? path.join(root, ".venv", "Scripts", "python.exe")
    : path.join(root, ".venv", "bin", "python");
}

// Candidate base interpreters for `setup`, tried in order. CELERIS_PYTHON overrides them.
export function pythonCandidates(platform = process.platform, env = process.env) {
  if (env.CELERIS_PYTHON) return [[env.CELERIS_PYTHON]];
  return platform === "win32" ? [["py", "-3.10"], ["python"]] : [["python3.10"], ["python3"], ["python"]];
}

export function childEnv(env = process.env) {
  const out = { ...env };
  for (const name of Object.keys(out)) {
    if (REMOVED_ENV.includes(name.toUpperCase())) delete out[name];
  }
  return out;
}

// Split the runner options of a target (for example --out DIR or --port=8502) from the extra arguments.
// Options are read from the start until the first other argument; a `--` ends them and is dropped.
// A runner option found later (before any further `--`) is an error.
export function parseOptions(target, args, env = process.env) {
  const known = OPTIONS[target] || {};
  const values = {};
  let i = 0;
  let separator = false;
  while (i < args.length) {
    const a = args[i];
    if (a === "--") {
      separator = true;
      i += 1;
      break;
    }
    const [name, inline] = a.includes("=") ? [a.slice(0, a.indexOf("=")), a.slice(a.indexOf("=") + 1)] : [a, undefined];
    if (!(name in known)) break;
    if (inline !== undefined) {
      values[name] = inline;
      i += 1;
    } else {
      if (i + 1 >= args.length) throw new Error(`option ${name} needs a value`);
      values[name] = args[i + 1];
      i += 2;
    }
  }
  const extra = args.slice(i);
  // A runner option after the first extra argument would be forwarded to Python and silently ignored (for
  // example Streamlit keeps port 8501), so stop with an error instead. Arguments after a `--` are not checked.
  const end = separator ? 0 : (extra.indexOf("--") === -1 ? extra.length : extra.indexOf("--"));
  for (const a of extra.slice(0, end)) {
    const name = a.includes("=") ? a.slice(0, a.indexOf("=")) : a;
    if (name in known) {
      throw new Error(`option ${name} must come before the other arguments (found after ${extra[0]}); `
        + `for example: npm run ${target} -- ${name} VALUE ${extra[0]} ...`);
    }
  }
  for (const [name, envName] of Object.entries(known)) {
    if (values[name] === undefined && env[envName]) values[name] = env[envName];
  }
  return { values, extra };
}

// Pure command building for every target except setup: returns what would run, without running it.
export function buildCommand(target, args = [], { platform = process.platform, env = process.env, root = ROOT } = {}) {
  if (!(target in TARGETS) || target === "setup") throw new Error(`buildCommand does not handle target ${target}`);
  const py = venvPython(root, platform);
  const { values, extra } = parseOptions(target, args, env);
  const overrides = {};
  let pyArgs;
  let message = null;
  switch (target) {
    case "pipeline":
      pyArgs = ["-m", "celeris_forecast", "run", ...extra];
      break;
    case "pipeline-fast": {
      const out = values["--out"] || path.join(os.tmpdir(), "celeris_fast");
      message = `Fast run output folder: ${out}`;
      pyArgs = ["-m", "celeris_forecast", "run", "--mode", "fast", "--out-root", out, ...extra];
      break;
    }
    case "quality":
      pyArgs = ["-m", "celeris_forecast", "quality", "--out-root", values["--root"] || ".", ...extra];
      break;
    case "test":
      pyArgs = ["-m", "pytest", "-q", ...extra];
      break;
    case "test-slow":
      pyArgs = ["-m", "pytest", "-q", "-m", "slow", ...extra];
      break;
    case "test-dashboard":
      pyArgs = ["-m", "pytest", "-q", "-m", "dashboard", "tests/test_dashboard_data.py",
        "tests/test_dashboard_app.py", ...extra];
      break;
    case "dashboard":
      if (values["--root"]) overrides.CELERIS_DASHBOARD_ROOT = values["--root"];
      pyArgs = ["-m", "streamlit", "run", "dashboard/app.py", "--server.address", values["--address"] || "localhost",
        "--server.port", values["--port"] || "8501", "--server.headless", "true", ...extra];
      break;
  }
  const removed = REMOVED_ENV.filter((n) => Object.keys(env).some((k) => k.toUpperCase() === n));
  return { cmd: py, args: pyArgs, cwd: root, env: { ...childEnv(env), ...overrides }, envOverrides: overrides,
    envRemoved: removed, message };
}

function fail(text, code = 1) {
  console.error(text);
  process.exitCode = code;
  return code;
}

function probePython(candidate, env) {
  const res = spawnSync(candidate[0], [...candidate.slice(1), "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
    { env, encoding: "utf-8", shell: false, windowsHide: true });
  if (res.error || res.status !== 0) return null;
  return res.stdout.trim();
}

function runSetup({ platform, dryRun, root }) {
  const env = childEnv(process.env);
  const py = venvPython(root, platform);
  const exists = fs.existsSync(py);
  const pipStep = { cmd: py, args: ["-m", "pip", "install", "-r", "requirements.txt"] };
  if (dryRun) {
    const steps = exists ? [pipStep]
      : [{ candidates: pythonCandidates(platform), args: ["-m", "venv", ".venv"] }, pipStep];
    console.log(JSON.stringify({ target: "setup", cwd: root, venv_exists: exists, steps,
      env_removed: REMOVED_ENV.filter((n) => n in process.env) }, null, 2));
    return 0;
  }
  if (!exists) {
    let base = null;
    let version = null;
    for (const cand of pythonCandidates(platform)) {
      version = probePython(cand, env);
      if (version) {
        base = cand;
        break;
      }
    }
    if (!base) {
      return fail("No Python interpreter found (tried " + pythonCandidates(platform).map((c) => c.join(" ")).join(", ")
        + "). Install Python 3.10 from https://www.python.org/downloads/ (on Windows tick the py launcher option),"
        + " or set CELERIS_PYTHON to the path of a Python 3.10 interpreter.");
    }
    if (version !== "3.10") {
      console.error(`Warning: ${base.join(" ")} is Python ${version}; the pinned versions in requirements.txt are for 3.10.`);
    }
    console.log(`Creating .venv/ with ${base.join(" ")} (Python ${version})`);
    const venv = spawnSync(base[0], [...base.slice(1), "-m", "venv", ".venv"], { cwd: root, env, stdio: "inherit" });
    if (venv.error || venv.status !== 0) return fail("Creating .venv/ failed.", venv.status || 1);
  } else {
    console.log(`.venv/ already exists (${py}), installing requirements.txt into it`);
  }
  const pip = spawnSync(pipStep.cmd, pipStep.args, { cwd: root, env, stdio: "inherit" });
  if (pip.error) return fail(`Could not start ${pipStep.cmd}: ${pip.error.message}`);
  process.exitCode = pip.status ?? 1;
  return process.exitCode;
}

export function main(argv, { root = ROOT } = {}) {
  let dryRun = ["1", "true"].includes((process.env.CELERIS_RUN_DRY || "").toLowerCase());
  let platform = process.platform;
  let i = 0;
  for (; i < argv.length; i += 1) {
    if (argv[i] === "--dry-run") dryRun = true;
    else if (argv[i] === "--platform" && i + 1 < argv.length) platform = argv[++i];
    else break;
  }
  const target = argv[i];
  const rest = argv.slice(i + 1);
  if (target === "--help" || target === "-h" || target === "help") {
    console.log(usage());
    return 0;
  }
  if (!target) return fail(usage(), 2);
  if (!(target in TARGETS)) return fail(`Unknown target: ${target}\n\n${usage()}`, 2);
  if (target === "setup") return runSetup({ platform, dryRun, root });

  let built;
  try {
    built = buildCommand(target, rest, { platform, env: process.env, root });
  } catch (err) {
    return fail(`${err.message}\n\n${usage()}`, 2);
  }
  const exists = fs.existsSync(built.cmd);
  if (dryRun) {
    console.log(JSON.stringify({ target, cmd: built.cmd, args: built.args, cwd: built.cwd, venv_exists: exists,
      env_overrides: built.envOverrides, env_removed: built.envRemoved, message: built.message }, null, 2));
    return 0;
  }
  if (!exists) return fail("The virtual environment is missing. Run `npm run setup` first.");
  if (built.message) console.error(built.message);

  const child = spawn(built.cmd, built.args, { cwd: built.cwd, env: built.env, stdio: "inherit", shell: false });
  // Ctrl+C reaches the child through the shared console; keep the runner alive until the child exits.
  const onSigint = () => {};
  const onSigterm = () => child.kill("SIGTERM");
  process.on("SIGINT", onSigint);
  process.on("SIGTERM", onSigterm);
  child.on("error", (err) => fail(`Could not start ${built.cmd}: ${err.message}`));
  child.on("close", (code, signal) => {
    process.off("SIGINT", onSigint);
    process.off("SIGTERM", onSigterm);
    process.exitCode = signal ? 1 : (code ?? 1);
  });
  return null;
}

function isMain() {
  if (!process.argv[1]) return false;
  try {
    return import.meta.url === pathToFileURL(fs.realpathSync(process.argv[1])).href;
  } catch {
    return false;
  }
}

if (isMain()) main(process.argv.slice(2));
