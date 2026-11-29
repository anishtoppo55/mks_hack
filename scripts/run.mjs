// Cross-platform task runner behind the npm scripts in package.json (Windows, macOS and Linux).
// Usage: node scripts/run.mjs [--dry-run] [--platform win32|linux|darwin] <target> [options] [--] [extra args]
// It mirrors the Makefile targets and calls the Python of .venv/ (.venv/Scripts/python.exe on Windows,
// .venv/bin/python elsewhere) with PYTHONPATH removed from the child environment. `setup` creates .venv/ with
// Python 3.10; when no 3.10 is installed it uses uv (on PATH, or pip-installed into a throwaway venv) to download one.
// Node standard library only.
import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

export const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

// Python version of .venv/ (requirements.txt is pinned for it) and the uv release used to download it when no
// Python 3.10 is installed (uv: https://docs.astral.sh/uv/, installed with pip into a throwaway venv).
export const PYTHON_VERSION = "3.10";
export const UV_VERSION = "0.13.10";
const BOOTSTRAP_DIR = ".uv-bootstrap";
// `setup --recreate` moves the old .venv/ here and restores it when the rebuild fails.
const RECREATE_BACKUP = ".venv-recreate-old";

export const TARGETS = {
  setup: "create .venv/ with Python 3.10 (downloaded through uv if not installed), install requirements.txt",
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

// Runner flags (options without a value), with the env variable that also turns them on (null: no variable).
const FLAGS = {
  setup: { "--recreate": null, "--no-download": "CELERIS_NO_DOWNLOAD" },
};

function truthy(value) {
  return ["1", "true", "yes"].includes(String(value || "").toLowerCase());
}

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
    "  npm run setup -- --recreate",
    "  npm run setup -- --no-download",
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
  return platform === "win32" ? [["py", "-3.10"], ["python"], ["py"]] : [["python3.10"], ["python3"], ["python"]];
}

// Pure choice of how `setup` creates .venv/, from the probe results [{candidate, version}] (version null when the
// candidate does not run). Returns {action, base, version, warning, error}; action is:
//   "venv"         <base> -m venv .venv (a Python 3.10 was found, CELERIS_PYTHON is set, or downloads are off)
//   "uv"           uv on PATH: uv venv --python 3.10 --seed .venv; base (may be null) is the fallback
//   "uv-bootstrap" pip install uv into a throwaway venv made with base, then the same uv command; base is also the
//                  fallback when that fails
//   "error"        nothing usable was found
export function planSetup({ probes, env = process.env, uvOnPath = false, noDownload = false }) {
  const found = probes.filter((p) => p.version);
  const tried = probes.map((p) => p.candidate.join(" ")).join(", ");
  if (env.CELERIS_PYTHON) {
    if (!found.length) {
      return { action: "error", base: null, version: null, warning: null,
        error: `CELERIS_PYTHON=${env.CELERIS_PYTHON} does not run as a Python interpreter.` };
    }
    const { candidate, version } = found[0];
    const warning = version === PYTHON_VERSION ? null
      : `CELERIS_PYTHON is Python ${version}; using it as asked, but requirements.txt is pinned for Python `
        + `${PYTHON_VERSION}. Unset CELERIS_PYTHON to let setup download Python ${PYTHON_VERSION}.`;
    return { action: "venv", base: candidate, version, warning, error: null };
  }
  const exact = found.find((p) => p.version === PYTHON_VERSION);
  if (exact) return { action: "venv", base: exact.candidate, version: exact.version, warning: null, error: null };
  const fallback = found[0] || null;
  const notExact = fallback
    ? `No Python ${PYTHON_VERSION} found (tried ${tried}); the first Python found is ${fallback.candidate.join(" ")}`
      + ` (Python ${fallback.version}).`
    : `No Python interpreter found (tried ${tried}).`;
  if (noDownload) {
    if (!fallback) {
      return { action: "error", base: null, version: null, warning: null,
        error: `${notExact} Downloads are off (--no-download or CELERIS_NO_DOWNLOAD), so setup cannot continue.` };
    }
    return { action: "venv", base: fallback.candidate, version: fallback.version, error: null,
      warning: `${notExact} Downloads are off (--no-download or CELERIS_NO_DOWNLOAD), so .venv/ uses Python `
        + `${fallback.version}; requirements.txt is pinned for ${PYTHON_VERSION} and may not install.` };
  }
  if (uvOnPath) {
    return { action: "uv", base: fallback && fallback.candidate, version: fallback && fallback.version,
      warning: null, error: null };
  }
  if (fallback) {
    return { action: "uv-bootstrap", base: fallback.candidate, version: fallback.version, warning: null,
      error: null };
  }
  return { action: "error", base: null, version: null, warning: null, error: notExact };
}

// uv command that creates .venv/ with Python 3.10 (downloaded to uv's own folder when it is not installed);
// --seed puts pip into it so the install step is the same as with a normal venv.
export function uvVenvArgs() {
  return ["venv", "--python", PYTHON_VERSION, "--seed", ".venv"];
}

// Paths of the throwaway venv that holds uv while setup runs.
export function bootstrapPaths(root, platform = process.platform) {
  const dir = path.join(root, BOOTSTRAP_DIR);
  const bin = platform === "win32" ? path.join(dir, "Scripts") : path.join(dir, "bin");
  return { dir, python: path.join(bin, platform === "win32" ? "python.exe" : "python"),
    uv: path.join(bin, platform === "win32" ? "uv.exe" : "uv") };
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
  const flags = FLAGS[target] || {};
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
    if (a in flags) {
      values[a] = true;
      i += 1;
      continue;
    }
    const [name, inline] = a.includes("=") ? [a.slice(0, a.indexOf("=")), a.slice(a.indexOf("=") + 1)] : [a, undefined];
    if (name in flags) throw new Error(`option ${name} takes no value`);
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
    if (name in known || name in flags) {
      throw new Error(`option ${name} must come before the other arguments (found after ${extra[0]}); `
        + `for example: npm run ${target} -- ${name}${name in flags ? "" : " VALUE"} ${extra[0]} ...`);
    }
  }
  for (const [name, envName] of Object.entries(known)) {
    if (values[name] === undefined && env[envName]) values[name] = env[envName];
  }
  for (const [name, envName] of Object.entries(flags)) {
    if (values[name] === undefined) values[name] = envName ? truthy(env[envName]) : false;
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

function uvOnPath(env) {
  const res = spawnSync("uv", ["--version"], { env, encoding: "utf-8", shell: false, windowsHide: true });
  return !res.error && res.status === 0;
}

// Steps that create .venv/ through uv for a plan of planSetup (empty for the other actions).
export function uvSteps(plan, root, platform = process.platform) {
  if (plan.action === "uv") return [{ cmd: "uv", args: uvVenvArgs() }];
  if (plan.action !== "uv-bootstrap") return [];
  const boot = bootstrapPaths(root, platform);
  return [
    { cmd: plan.base[0], args: [...plan.base.slice(1), "-m", "venv", boot.dir] },
    { cmd: boot.python, args: ["-m", "pip", "install", "--disable-pip-version-check", `uv==${UV_VERSION}`] },
    { cmd: boot.uv, args: uvVenvArgs() },
  ];
}

const NO_PYTHON_HINT = `Install Python ${PYTHON_VERSION} from https://www.python.org/downloads/ (on Windows tick the py`
  + " launcher option), or install uv (https://docs.astral.sh/uv/getting-started/installation/) so setup can download"
  + ` Python ${PYTHON_VERSION}, or set CELERIS_PYTHON to the path of a Python ${PYTHON_VERSION} interpreter.`;

function step(s, { root, env }) {
  const res = spawnSync(s.cmd, s.args, { cwd: root, env, stdio: "inherit", shell: false });
  if (res.error) console.error(`Could not start ${s.cmd}: ${res.error.message}`);
  return !res.error && res.status === 0;
}

// Path of <root>/<name> after checking that it is a virtual environment folder directly under the workspace (never a
// path outside it). Missing folders pass; a folder without pyvenv.cfg is refused.
function checkedVenvDir(root, name) {
  const dir = path.resolve(root, name);
  if (path.dirname(dir) !== path.resolve(root) || path.basename(dir) !== name) {
    throw new Error(`refusing to touch ${dir}`);
  }
  if (fs.existsSync(dir) && !fs.lstatSync(dir).isSymbolicLink() && !fs.existsSync(path.join(dir, "pyvenv.cfg"))) {
    throw new Error(`${dir} has no pyvenv.cfg, so it does not look like a virtual environment; delete it yourself`);
  }
  return dir;
}

// Delete <root>/.venv only, and only when it looks like a virtual environment.
function removeVenv(root, name = ".venv") {
  const dir = checkedVenvDir(root, name);
  if (fs.existsSync(dir)) fs.rmSync(dir, { recursive: true, force: true });
}

// createVenv falls back to the other Python when uv fails, unless fallback is false (--recreate of a Python 3.10
// .venv/, which is then restored instead of being replaced by another version).
function createVenv(plan, { root, env, platform, fallback = true }) {
  const withBase = (base, version) => {
    console.log(`Creating .venv/ with ${base.join(" ")} (Python ${version})`);
    return step({ cmd: base[0], args: [...base.slice(1), "-m", "venv", ".venv"] }, { root, env });
  };
  if (plan.warning) console.error(`Warning: ${plan.warning}`);
  if (plan.action === "venv") return withBase(plan.base, plan.version);
  console.log(`No Python ${PYTHON_VERSION} found; creating .venv/ with Python ${PYTHON_VERSION} through uv`
    + (plan.action === "uv" ? " (found on PATH)" : ` ${UV_VERSION} (installed with pip into ${BOOTSTRAP_DIR}/, removed`
      + " afterwards)") + `. uv downloads Python ${PYTHON_VERSION} into its own folder if needed (internet access).`);
  const boot = bootstrapPaths(root, platform);
  let ok = true;
  try {
    if (plan.action === "uv-bootstrap") fs.rmSync(boot.dir, { recursive: true, force: true });
    for (const s of uvSteps(plan, root, platform)) {
      if (!step(s, { root, env })) {
        ok = false;
        break;
      }
    }
  } finally {
    if (plan.action === "uv-bootstrap") fs.rmSync(boot.dir, { recursive: true, force: true });
  }
  if (ok) return true;
  // .venv/ did not exist before this run, so whatever uv left there is incomplete.
  removeVenv(root);
  if (!fallback) {
    console.error(`uv could not create .venv/ with Python ${PYTHON_VERSION} (no internet access?).`);
    return false;
  }
  if (!plan.base) {
    console.error(`uv could not create .venv/ with Python ${PYTHON_VERSION}, and no other Python was found.`);
    return false;
  }
  console.error(`Warning: uv could not create .venv/ with Python ${PYTHON_VERSION} (no internet access?). Falling back`
    + ` to ${plan.base.join(" ")} (Python ${plan.version}); requirements.txt is pinned for ${PYTHON_VERSION} and may`
    + ` not install. To get ${PYTHON_VERSION}: install Python ${PYTHON_VERSION}, or set CELERIS_PYTHON to one, or run`
    + " `npm run setup -- --recreate` again with internet access.");
  return withBase(plan.base, plan.version);
}

function runSetup({ platform, dryRun, root, args = [] }) {
  let opts;
  try {
    opts = parseOptions("setup", args, process.env);
  } catch (err) {
    return fail(`${err.message}\n\n${usage()}`, 2);
  }
  if (opts.extra.length) return fail(`setup takes only --recreate and --no-download (got ${opts.extra.join(" ")})`, 2);
  const recreate = opts.values["--recreate"];
  const noDownload = opts.values["--no-download"];
  const env = childEnv(process.env);
  const py = venvPython(root, platform);
  const venvDir = path.join(root, ".venv");
  const exists = fs.existsSync(py);
  const create = !exists || recreate;
  const venvVersion = exists ? probePython([py], env) : null;
  const pipStep = { cmd: py, args: ["-m", "pip", "install", "-r", "requirements.txt"] };
  let plan = null;
  let probes = [];
  let uvFound = false;
  if (create) {
    probes = pythonCandidates(platform).map((candidate) => ({ candidate, version: probePython(candidate, env) }));
    uvFound = !noDownload && uvOnPath(env);
    plan = planSetup({ probes, env: process.env, uvOnPath: uvFound, noDownload });
  }
  if (dryRun) {
    const steps = create ? [{ candidates: pythonCandidates(platform), args: ["-m", "venv", ".venv"] }, pipStep]
      : [pipStep];
    console.log(JSON.stringify({ target: "setup", cwd: root, venv_exists: exists, venv_version: venvVersion,
      python_version: PYTHON_VERSION, recreate, download_enabled: !noDownload, uv_version: UV_VERSION,
      uv_on_path: uvFound, probes, plan, uv_steps: plan ? uvSteps(plan, root, platform) : [], steps,
      env_removed: REMOVED_ENV.filter((n) => n in process.env) }, null, 2));
    return 0;
  }
  if (!create) {
    if (!venvVersion) {
      return fail(`${py} does not run (its base Python may have been removed or moved). Run`
        + " `npm run setup -- --recreate` to rebuild .venv/.");
    }
    console.log(`.venv/ already exists: ${py} (Python ${venvVersion}); installing requirements.txt into it`);
    if (venvVersion !== PYTHON_VERSION) {
      console.error(`Warning: .venv/ uses Python ${venvVersion}, but requirements.txt is pinned for Python`
        + ` ${PYTHON_VERSION}. Run \`npm run setup -- --recreate\` to rebuild .venv/ with Python ${PYTHON_VERSION}.`);
    }
  } else {
    if (fs.existsSync(venvDir) && !recreate) {
      return fail(`${venvDir} exists but has no ${path.relative(root, py)}. Run \`npm run setup -- --recreate\``
        + " to rebuild it.");
    }
    if (plan.action === "error") return fail(`${plan.error} ${NO_PYTHON_HINT}`);
    // --recreate moves the old .venv/ aside first and deletes it only after the new one works, so a rebuild without
    // internet access cannot replace a working .venv/ with a broken one or (for a Python 3.10 .venv/) another version.
    const backup = path.join(root, RECREATE_BACKUP);
    let moved = false;
    if (recreate && fs.existsSync(venvDir)) {
      if (fs.existsSync(backup)) {
        return fail(`${backup} is left from an earlier \`setup --recreate\` that did not finish. If .venv/ is`
          + ` missing or broken, rename ${RECREATE_BACKUP} back to .venv; otherwise delete it. Then run setup again.`);
      }
      try {
        checkedVenvDir(root, ".venv");
        fs.renameSync(venvDir, backup);
      } catch (err) {
        return fail(`Could not move .venv/ aside: ${err.message}`);
      }
      moved = true;
      console.log(`Moved ${venvDir} to ${backup} (--recreate); it is deleted once the new .venv/ is created, and put`
        + " back if the rebuild fails");
    }
    const restore = (why) => {
      try {
        removeVenv(root);
        fs.renameSync(backup, venvDir);
      } catch (err) {
        return fail(`${why} Could not put the previous .venv/ back (${err.message}); it is in ${backup}.`);
      }
      return fail(`${why} The previous .venv/${venvVersion ? ` (Python ${venvVersion})` : ""} was put back`
        + " unchanged.");
    };
    const failed = (why) => (moved ? restore(why) : fail(why));
    let made;
    try {
      made = createVenv(plan, { root, env, platform, fallback: !(moved && venvVersion === PYTHON_VERSION) });
    } catch (err) {
      return failed(`Creating .venv/ failed: ${err.message}.`);
    }
    if (!made || !fs.existsSync(py)) return failed("Creating .venv/ failed.");
    if (moved) {
      try {
        fs.rmSync(backup, { recursive: true, force: true });
      } catch (err) {
        console.error(`Warning: could not delete the previous .venv/ in ${backup} (${err.message}); delete it`
          + " yourself.");
      }
    }
    const version = probePython([py], env);
    console.log(`.venv/ uses ${py} (Python ${version})`);
    if (version !== PYTHON_VERSION) {
      console.error(`Warning: .venv/ uses Python ${version}, not ${PYTHON_VERSION}; requirements.txt is pinned for`
        + ` ${PYTHON_VERSION}.`);
    }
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
  if (target === "setup") return runSetup({ platform, dryRun, root, args: rest });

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
