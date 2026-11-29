# Usage reference

This is the detailed reference for the commands, the pipeline, the dashboard and the tests. For the short setup and
launch steps see [README.md](../README.md). For the method (cleaning, analysis, features, model) see
[Project_report.md](../Project_report.md).

Run every command from the workspace root (the folder that holds `package.json`).

- [Requirements](#requirements)
- [How the npm runner works](#how-the-npm-runner-works)
- [Commands and options](#commands-and-options)
- [Files not in the repository](#files-not-in-the-repository)
- [Setup in detail](#setup-in-detail)
- [Running the pipeline](#running-the-pipeline)
- [Launching the dashboard](#launching-the-dashboard)
- [Tests](#tests)
- [Troubleshooting](#troubleshooting)
- [Project layout](#project-layout)
- [Outputs](#outputs)
- [Notebooks and the package](#notebooks-and-the-package)

## Requirements

- Python 3.10 for `.venv/` (the pinned package versions are in `requirements.txt`). Installing it yourself is
  recommended but not required: with any Python 3.8 or newer, or with [uv](https://docs.astral.sh/uv/) alone,
  `npm run setup` downloads Python 3.10 through uv (internet access needed the first time; see
  [Setup in detail](#setup-in-detail)).
  - Windows: the installer from [python.org](https://www.python.org/downloads/) (3.10.x), with the option that
    installs the `py` launcher ticked.
  - macOS and Linux: `python3.10` from the package manager (for example `brew install python@3.10` or
    `sudo apt install python3.10 python3.10-venv`) or from [pyenv](https://github.com/pyenv/pyenv).
- Node.js 18 or newer with npm (the LTS installer from [nodejs.org](https://nodejs.org/)) on any OS: Windows, macOS or
  Linux. The commands are npm scripts (`npm run <target>`) and work the same in cmd, PowerShell and a Unix shell.
  On Linux and macOS the same targets also work with `make <target>`. Every command also has a plain Python form.
  The install commands for Node.js, npm and uv on each OS are in
  [the README](../README.md#1-install-the-prerequisites).
- Git, to clone the repository. Not needed if you build from the source zip: unzip it, open a terminal in the
  `mks_hack` folder and run the same commands.
- Memory: the full model stage needs about 3 GB of free memory. The dashboard needs about 0.5 GB.

The npm commands have been run on Linux only. On Windows the runner's commands and paths are checked by the tests in
dry-run mode, but `npm run setup`, the pipeline, the tests and the dashboard have not been run on a Windows machine yet.

## How the npm runner works

`package.json` has no npm dependencies, so `npm install` is not needed (running it is harmless). Each npm script runs
`scripts/run.mjs`, a small Node script that only uses the Node standard library. It calls the Python of `.venv/`
(`.venv\Scripts\python.exe` on Windows, `.venv/bin/python` on macOS and Linux) from the workspace root and removes
`PYTHONPATH` from the environment of that process only.

The targets are `setup`, `pipeline`, `pipeline-fast`, `quality`, `test`, `test-slow`, `test-dashboard` and
`dashboard`. Run `node scripts/run.mjs --help` for the list. To see the command a target would run without running
it, use `node scripts/run.mjs --dry-run <target>` (for example `node scripts/run.mjs --dry-run dashboard --port 8502`);
it prints the Python path, the arguments and the environment changes as JSON.

## Commands and options

Pass options and extra arguments after `--`, for example:

```bash
npm run pipeline -- --stages model             # extra CLI options for python -m celeris_forecast run
npm run pipeline-fast -- --out my_fast_run     # fast run into my_fast_run instead of the temp folder
npm run pipeline-fast -- --out my_fast_run --stages clean
npm run quality -- --root my_fast_run          # rebuild the data-quality report of another out-root
npm test -- -k quality                         # extra pytest options
npm run test-slow
npm run test-dashboard
npm run dashboard -- --port 8502               # another port
npm run dashboard -- --address 0.0.0.0         # reachable from other machines on the network (no login)
npm run dashboard -- --root my_fast_run        # read the pipeline outputs of another out-root
```

The runner reads its own options (`--out`, `--root`, `--port`, `--address`) at the start of the arguments and passes
everything after them to Python. A runner option placed after another argument (for example
`npm run dashboard -- --server.runOnSave true --port 8502`) stops the runner with an error instead of being ignored;
put it first. Arguments after a second `--` go to Python unchanged.

### make equivalents (Linux, macOS)

| make (Linux, macOS) | npm (every OS) |
| --- | --- |
| `make setup` | `npm run setup` |
| `make pipeline` | `npm run pipeline` |
| `make pipeline ARGS="--stages model"` | `npm run pipeline -- --stages model` |
| `make pipeline-fast` | `npm run pipeline-fast` |
| `make pipeline-fast OUT=DIR` | `npm run pipeline-fast -- --out DIR` |
| `make pipeline-fast OUT=DIR ARGS="--stages clean"` | `npm run pipeline-fast -- --out DIR --stages clean` |
| `make quality` | `npm run quality` |
| `make quality QUALITY_ROOT=DIR` | `npm run quality -- --root DIR` |
| `make test` | `npm test` (or `npm run test`) |
| `make test-slow` | `npm run test-slow` |
| `make test-dashboard` | `npm run test-dashboard` |
| `make dashboard` | `npm run dashboard` |
| `make dashboard PORT=8502` | `npm run dashboard -- --port 8502` |
| `make dashboard ADDRESS=0.0.0.0` | `npm run dashboard -- --address 0.0.0.0` |
| `make dashboard DASHBOARD_ROOT=DIR` | `npm run dashboard -- --root DIR` |

The make targets call `.venv/bin/python` but, unlike the npm scripts, keep `PYTHONPATH`. If your shell sets it (for
example for ROS), use the npm scripts or run `env -u PYTHONPATH make test`.

### Environment variables

The runner also reads the make variable names `OUT`, `QUALITY_ROOT`, `PORT`, `ADDRESS` and `DASHBOARD_ROOT` from the
environment when the option is not given. To set an environment variable for the current window:

```bash
# PowerShell
$env:PORT = "8502"
npm run dashboard
# cmd
set PORT=8502
npm run dashboard
# macOS and Linux
PORT=8502 npm run dashboard
```

`npm run setup` looks for Python in this order: `py -3.10`, `python`, then `py` on Windows; `python3.10`, `python3`,
then `python` on macOS and Linux. It uses the first one that is Python 3.10. If none is, it downloads Python 3.10
through uv (see [Setup in detail](#setup-in-detail)). Set `CELERIS_PYTHON` to the full path of an interpreter to choose
one yourself, for example `$env:CELERIS_PYTHON = "C:\Python310\python.exe"` in PowerShell or
`set CELERIS_PYTHON=C:\Python310\python.exe` in cmd. Setup then uses exactly that interpreter, never downloads, and
prints a warning when it is not Python 3.10. `CELERIS_NO_DOWNLOAD=1` has the same effect as
`npm run setup -- --no-download`. When `.venv/` already exists, setup only installs `requirements.txt` into it.

### Without npm

Call the venv Python directly. On Windows (cmd or PowerShell):

```bat
py -3.10 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m celeris_forecast run --mode fast --out-root %TEMP%\celeris_fast
.venv\Scripts\python -m celeris_forecast quality --out-root .
.venv\Scripts\python -m streamlit run dashboard/app.py --server.address localhost --server.port 8501
```

In PowerShell write `$env:TEMP\celeris_fast` instead of `%TEMP%\celeris_fast`. On macOS and Linux use `.venv/bin/python`
in the same commands.

## Files not in the repository

Three kinds of large, regenerable files are listed in `.gitignore` and are not committed:

- `data/processed/features_train.parquet` (about 50 MB) and `data/processed/features_pc_uplift.parquet`: written by
  the `features` stage.
- `outputs/runs/<run_id>/backtest_predictions.parquet`: written by the `model` stage. The copy the dashboard reads,
  `data/processed/backtest_predictions.parquet`, is committed.

The dashboard, `npm test` and `npm run quality` do not need them. To rebuild them after a fresh clone or unzip, run
`npm run pipeline` (about 20 minutes; it rewrites the files in `data/processed`, `reports` and `outputs`), or only the
feature tables with `npm run pipeline -- --stages features --inputs-root .` (under a minute; it rewrites the
feature tables and `reports/features`, refreshes `reports/data_quality.json` and writes `outputs/pipeline_manifest.json`).
`npm run test-slow` needs the feature tables: the parity tests are skipped with a reason
while they are missing. The model-stage command in
[Reproducing the r5_level submission](#reproducing-the-r5_level-submission) also needs them.

## Setup in detail

```bash
npm run setup      # any OS; or make setup on Linux and macOS
# or, without npm or make, on macOS and Linux:
python3.10 -m venv .venv
.venv/bin/pip install -r requirements.txt
# on Windows:
py -3.10 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

`npm run setup` and `make setup` create `.venv/` only when the venv Python (`.venv/bin/python`, on Windows
`.venv\Scripts\python.exe`) does not exist yet, then install `requirements.txt` into it (a few minutes the first
time). Run it again after `requirements.txt` changes; it reuses the existing `.venv/`. All npm scripts and make
targets call that Python.

How `npm run setup` gets Python 3.10 for a new `.venv/`:

1. If one of the interpreters in the search order (see [Environment variables](#environment-variables)) is Python
   3.10, it runs `<that python> -m venv .venv`.
2. Otherwise, if the `uv` command is on PATH, it runs `uv venv --python 3.10 --seed .venv`. uv uses an installed
   Python 3.10 it can find, or downloads a standalone CPython 3.10 into its own folder: on Windows
   `%APPDATA%\uv\data\python`, elsewhere `~/.local/share/uv/python` (unless `UV_PYTHON_INSTALL_DIR` is set; with uv
   installed, `uv python dir` prints it). `.venv/` keeps using that Python, so do not delete that folder while you use
   `.venv/`. To remove the downloaded Python later, delete its `cpython-3.10.*` folder there together with `.venv/`.
   `--seed` puts pip into `.venv/`.
3. Otherwise it uses the first other Python it found (for example 3.12) to make a temporary venv in `.uv-bootstrap/`,
   installs the pinned uv release there with `pip install uv==<version>` (the version is `UV_VERSION` in
   `scripts/run.mjs`), runs the same `uv venv` command, and deletes `.uv-bootstrap/`. Nothing is installed into your
   system Python.
4. If uv fails (for example without internet access), setup falls back to `<other python> -m venv .venv` and prints a
   warning that `.venv/` is not Python 3.10, with the ways to fix it.
5. If no Python and no uv are found, setup stops with `No Python interpreter found`.

After creating `.venv/` setup prints the venv Python and its version, for example
`.venv/ uses /path/to/.venv/bin/python (Python 3.10)`. When `.venv/` already exists, setup prints the same line and
warns when it is not Python 3.10.

| Option | Effect |
| --- | --- |
| `npm run setup -- --recreate` | Build `.venv/` again. The old `.venv/` (only if it holds `pyvenv.cfg`) is moved to `.venv-recreate-old/`, deleted once the new one is created, and put back if the rebuild fails. A Python 3.10 `.venv/` is never replaced by another version: when uv cannot download 3.10 (no internet access), setup puts the old one back and exits with an error |
| `npm run setup -- --no-download` | Never use uv; without Python 3.10 use the Python found, with a warning (same as `CELERIS_NO_DOWNLOAD=1`) |
| `node scripts/run.mjs --dry-run setup` | Print the plan as JSON (interpreters found, chosen action, uv steps) without running it |

`make setup` uses `python3.10` when it exists, else `uv venv --python 3.10 --seed .venv` when `uv` is on PATH, else
`python3` with a warning. When `uv venv` fails (for example without internet access) it also falls back to `python3`
with a warning, like `npm run setup`. It does not install uv for you and has no `--recreate`: to rebuild, delete
`.venv/` and run `make setup` again. It prints the Python version of `.venv/` at the end.

Every pinned package has a wheel for CPython 3.10 on Windows (win_amd64), Linux and
macOS, so no compiler is needed. If matplotlib complains about its config folder, set `MPLCONFIGDIR` to a writable
folder (for example `/tmp/mpl`, or `%TEMP%\mpl` on Windows).

### Running the notebooks

The notebooks run from the `notebooks/` folder with the venv's Jupyter, for example:

```bash
cd notebooks
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 02_cleaning.ipynb
# on Windows:
..\.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 02_cleaning.ipynb
```

Executing a notebook rewrites the files it writes (the same files as the matching pipeline stage). The notebooks write
their CSV files with LF line endings (`lineterminator="\n"`) on every OS, like the pipeline, so a rerun with unchanged
results should leave the committed files byte for byte the same. On Windows this has not been tried.

## Running the pipeline

### The one command

```bash
npm run pipeline    # or make pipeline
# same as:
.venv/bin/python -m celeris_forecast run
# on Windows:
.venv\Scripts\python -m celeris_forecast run
```

This runs the four stages in order and overwrites the files in `data/processed`, `reports` and `outputs`:

1. `clean` (notebook 02): parse, deduplicate and repair the raw files, build the monthly demand grid and the anomaly register.
2. `eda` (notebook 03): seasonal indices, intermittency classes, powertrain trends, macro lags, launch curves and the series profile.
3. `features` (notebook 04): the training table (1,040,076 rows x 100 columns, 22 origins) and the test table (58,219 x 95).
4. `model` (notebook 05, run `r5_level`): backtest on 3 folds plus a holdout fold, LightGBM Tweedie with the round count chosen
   from `ROUND_GRID`, the final fit at origin 2026-10, the business rules, the P10 / P50 / P90 bands and the submission.

The data-quality report (`reports/data_quality.json`) is written after `clean` and refreshed at the end; the manifest
(`outputs/pipeline_manifest.json`) is written at the end of every run. The repository holds a data-quality report
built by `npm run quality` (`make quality`); the manifest is not in the repository until a pipeline run creates it. If a stage stops with any error, the report gets a failed check
`pipeline: stage <name> finished` under that stage (status `fail`) and the manifest gets status `failed`. The check
stays, also through runs of other stages, until that stage runs again and finishes. Each stage prints its runtime,
peak memory and row counts.

Runtime and memory on the development machine (8 cores): about 35 seconds for clean, eda and features together and
about 18 minutes for the model stage in full mode. Measured peak memory is 1.72 GB for clean, eda and features and
1.88 GB for a fast end-to-end run. The full-mode model stage trains up to 1,200 rounds per fit and was not measured
in the package; keep about 3 GB of memory free for it. Fast mode (`--mode fast`) trains with 10 and 20 rounds instead
of 300 to 1,200 and runs all four stages in about 1.5 minutes; its forecast is only a code check.

`npm run pipeline-fast` runs all four stages with the fast model into `<temp folder>/celeris_fast` and leaves the
workspace files alone, so it is the safe way to check that the pipeline runs. The temp folder is `/tmp` on Linux (the
`TMPDIR` folder on macOS) and `%TEMP%` on Windows; the runner prints the folder it uses.

### Options

| Option | Meaning |
| --- | --- |
| `--stages clean,eda,features,model` | Run only these stages (always in pipeline order) |
| `--from STAGE --to STAGE` | Run a range of stages |
| `--mode full` or `--mode fast` | `fast` sets `ROUND_GRID` to [10, 20] and the run tag to `<RUN_TAG>_fast`. A fast run that includes the model stage needs an `--out-root` other than the workspace root, so it can never replace the published submission |
| `--out-root DIR` | Write `data/processed`, `reports` and `outputs` under DIR (default: the workspace root) |
| `--raw-dir DIR` | Folder with the raw CSVs (default: `student_data/`) |
| `--inputs-root DIR` | Read upstream tables whose stage does not run in this call from DIR (for example `--stages model --inputs-root .`). Tables of a stage that ran earlier in the same call are read from `--out-root` |
| `--config PATH` | Model run options as JSON (default: `celeris_forecast/configs/r5_level.json`) |
| `--run-tag TAG` | Run id of the model stage, the folder name under `outputs/runs/` |

Other commands:

```bash
npm run pipeline-fast                 # all stages, fast model, into <temp folder>/celeris_fast (-- --out DIR to change)
npm run quality                       # rebuild reports/data_quality.json from the files in the workspace (-- --root DIR to change)
npm run pipeline -- --stages model    # extra CLI options
.venv/bin/python -m celeris_forecast quality --out-root /tmp/celeris_fast
```

The make forms are `make pipeline-fast OUT=...`, `make quality QUALITY_ROOT=...` and
`make pipeline ARGS="--stages model"`.

### Reproducing the r5_level submission

The full model stage reproduces the published run `r5_level`: `outputs/submission.csv` md5
`5f03b9b3050d859ce78e06c6ed6dbbd4`, pooled backtest WAPE 0.289286, holdout WAPE 0.287561, bias -0.062599 (backtest)
and +0.051789 (holdout), 800 rounds, P50 total 2,885,456 units. To check this without touching the workspace files,
write to a scratch folder and read the inputs from the workspace (about 18 minutes, needs about 3 GB of free memory):

```bash
.venv/bin/python -m celeris_forecast run --stages model --inputs-root . --out-root /tmp/celeris_full
md5sum /tmp/celeris_full/outputs/submission.csv          # macOS: md5 /tmp/celeris_full/outputs/submission.csv
# or on any OS (writes into the folder celeris_full/ in the workspace; delete it afterwards):
npm run pipeline -- --stages model --inputs-root . --out-root celeris_full
```

On Windows, write to `%TEMP%\celeris_full` (cmd) or `$env:TEMP\celeris_full` (PowerShell) and check the md5 with
`Get-FileHash -Algorithm MD5 $env:TEMP\celeris_full\outputs\submission.csv` in PowerShell or
`certutil -hashfile %TEMP%\celeris_full\outputs\submission.csv MD5` in cmd. The same commands with
`outputs\submission.csv` check the committed file. The pipeline writes CSV and JSON files as UTF-8 with LF line
endings on every OS, and `.gitattributes` keeps the committed CSVs byte for byte, so line endings and encoding do not
change the md5 on Windows. Whether a Windows run gives the same numbers has not been checked: the LightGBM and NumPy
wheels for Windows are built with a different compiler and math library, so the last digits of some forecasts could
differ.

## Launching the dashboard

A local Streamlit app in two parts with shared filters. It only reads the pipeline output files; every number on it
comes from those files. The repository already holds the cleaned tables, reports and the published `r5_level`
forecast, so the dashboard works without running the pipeline first.

```bash
npm run setup                               # installs streamlit and plotly from requirements.txt
npm run quality                             # optional: the Data health page reads reports/data_quality.json
npm run dashboard                           # or: .venv/bin/streamlit run dashboard/app.py --server.address localhost
npm run dashboard -- --port 8502            # another port
npm run dashboard -- --address 0.0.0.0      # also reachable from other machines on the network (no login)
npm run dashboard -- --root /tmp/celeris_full
# same as: CELERIS_DASHBOARD_ROOT=/tmp/celeris_full .venv/bin/streamlit run dashboard/app.py
# make forms (Linux, macOS): make dashboard PORT=8502, ADDRESS=0.0.0.0, DASHBOARD_ROOT=/tmp/celeris_full
```

On Windows the direct form is `.venv\Scripts\streamlit run dashboard/app.py --server.address localhost`, and
`CELERIS_DASHBOARD_ROOT` is set with `$env:CELERIS_DASHBOARD_ROOT = "C:\path\to\root"` (PowerShell) or
`set CELERIS_DASHBOARD_ROOT=C:\path\to\root` (cmd) before it.

Then open [http://localhost:8501](http://localhost:8501) and stop the server with Ctrl+C. `npm run dashboard` and
`make dashboard` bind the server to `localhost`, so only this machine can open it. The app has no login and its
download view exports the filtered history, forecast and backtest data, so use `--address 0.0.0.0`
(`ADDRESS=0.0.0.0`) or a specific interface address only when you mean to share it on a trusted network. Running
`.venv/bin/streamlit run dashboard/app.py` directly uses Streamlit's default, which listens on every interface; add
`--server.address localhost` to keep it local. `CELERIS_DASHBOARD_ROOT` (default: the workspace root) is the
`--out-root` whose `data/processed`, `reports` and `outputs` the app reads. If a required file is missing, the app
says which one and stops. `reports/data_quality.json` is optional: until `npm run quality` (or `make quality`, or a
pipeline run) writes it, the Data health page shows a note to run it instead of the check status.

The sidebar has the filters for product family, SKU, region, sales channel and customer (empty means all). Each list
only offers values that fit the selections above it. The filters stay set when you switch pages, and every view applies
them. `Reset filters` clears them. The sidebar also shows the data root, the model run id from
`outputs/runs/r5_level/settings.json` and the timestamps of the main files.

| Part | View | What it shows | Files read |
| --- | --- | --- | --- |
| Training data | Executive overview: history | Demand, sales and revenue of the last 12 months vs the 12 before; units and revenue from 2019-01 into the forecast on one timeline (forecast window shaded); mix by family, region and channel, history vs forecast | `clean_monthly.parquet`, `forecast_quantiles.csv`, `submission.csv`, `sku_master_clean.parquet` |
| Training data | Data health | Status and failed checks of `reports/data_quality.json` (or a note to run `npm run quality`); the 35 issues by type and file with rows changed or flagged; register rows by category, file and month; raw vs cleaned rows, duplicates, missing cells and the cleaned status counts | `cleaning_summary.csv`, `anomaly_register.csv`, `dataset_overview.csv`, `issue_register.csv`, `clean_monthly.parquet`, `data_quality.json` (optional) |
| Training data | Demand explorer | Demand vs sales for the filtered set and for one chosen series with launch and EOL markers; top customers and families; seasonal index of the filtered set and the EDA index by region or family x region; share of zero months, SB class and a zero-month heatmap; lifecycle table | `clean_monthly.parquet`, `series_profile.parquet`, `sku_master_clean.parquet`, `reports/eda/seasonal_index_*.csv` |
| Training data | Anomaly monitor | One series (default: most register rows within the filters) with every register row as a marker colored by category (hover: issue, column, old and new value, action) and the stockout, constraint, one-off, COVID and ERP flags; the register rows filtered by issue type, category and action with counts per issue | `anomaly_register.csv`, `clean_monthly.parquet` |
| Prediction | Executive overview: forecast | Headline 19-month forecast P10 / P50 / P90 units, P50 revenue at 2026 prices and the change vs the last 19 months of demand; model facts of the published run; the same timelines and mix | as the history overview, plus `outputs/runs/run_log.csv` and `settings.json` |
| Prediction | Forecast & accuracy | History and forecast P50 with the P10-P90 band; backtest WAPE and bias overall and by family, region, horizon and horizon bucket for a chosen model and fold, next to seasonal naive; forecast totals per series and a CSV download of the filtered rows | `forecast_quantiles.csv`, `reports/modeling/backtest_metrics.csv`, `data/processed/backtest_predictions.parquet` |

The optional views read the same files plus the EDA, stockout and cold-start outputs:

| Part | View | What it shows | Files read |
| --- | --- | --- | --- |
| Training data | Macro lead/lag | Heatmap of indicator x lag (0 to 6 months) for one family and one correlation window (full, ex-COVID, 2021-H2 to 2022, 2023 to 2026) with the best lag marked and a star where it survives the EDA checks; the macro indicators 2019-01 to 2028-05 with the forecast window shaded | `reports/eda/macro_lag_correlations.csv`, `reports/eda/macro_best_lag.csv`, `macro_clean.parquet` |
| Training data | Stockouts and lost sales | Requested, shipped, backordered and lost units per month; lost units by family, region and reason; Units_Demand - Units_Sold per month; top 20 series by lost units | `stockouts_clean.parquet`, `clean_monthly.parquet`, `sku_master_clean.parquet` |
| Prediction | What-if: macro shift | Shift of one indicator from 2026-11 (default ISM_Manufacturing_PMI -3 points): base vs adjusted P10 / P50 / P90 and the per-family coefficient, lag, R2 and n. A sensitivity estimate outside the model (see below) | `forecast_quantiles.csv`, `clean_monthly.parquet`, `macro_clean.parquet`, `reports/eda/macro_best_lag.csv` |
| Prediction | Procurement plan (P90) | P50, P90 and safety stock (P90 - P50) per SKU or SKU x region, monthly or quarterly; CSV download | `forecast_quantiles.csv` |
| Prediction | Lifecycle: EOL and launches | Launch to EOL bars per SKU; SKUs with EOL inside the forecast window with the P50 up to and after EOL (0 after EOL); the 3 planned launches with predecessor, launch, predecessor EOL and ramp factors, and a chart of the predecessor taper and successor ramp | `sku_master_clean.parquet`, `forecast_quantiles.csv`, `clean_monthly.parquet`, `data/processed/cold_start_base.csv` |
| Prediction | Planner exception list | Forecast series to review with reason codes: CHANGE (P50 next 12 months vs last 12 months of demand beyond +/-50%), WIDE_BAND ((P90 - P10) / P50 above 1.2), EOL_IN_WINDOW, COLD_START (no history), DORMANT (6+ months without an order), HIGH_WAPE (holdout fold 2025-03 WAPE above 60% with 50+ actual units), MANY_ANOMALIES (50+ register rows). Thresholds are in-page sliders; CSV download | `forecast_quantiles.csv`, `clean_monthly.parquet`, `series_profile.parquet`, `sku_master_clean.parquet`, `backtest_predictions.parquet`, `anomaly_register.csv` |
| Export | Data download | CSV of the filtered history, forecast (P10 / P50 / P90 and P50 revenue), backtest rows and anomaly register rows | `clean_monthly.parquet`, `forecast_quantiles.csv`, `backtest_predictions.parquet`, `anomaly_register.csv` |

### Dashboard limitations

- The backtest rows, the stockouts and the anomaly register have no sales channel or customer columns. Filters on a
  dimension a file does not have go through the (SKU, region) series keys of history and forecast: sales channel in
  the backtest rows, and channel and customer in the stockouts and the anomaly register. The exception list is built
  per series and filtered the same way. 23 of the 3,093 series changed channel or customer over time; for those, a
  channel or customer filter keeps the whole series in those files, while history and forecast are filtered row by
  row. The filter caption on each page says so when a channel or customer filter is set.
- Forecast revenue is forecast units times the last 2026 list price of the SKU, so 2027 and 2028 are at 2026 prices;
  the 3 cold-start SKUs take their predecessor's price.
- The what-if is a sensitivity estimate and does not re-run the r5_level model. For each family the app fits an OLS
  of like-for-like log YoY Units_Demand on the indicator's 12-month change (Auto_Production_YoY_Pct: its level) at
  the family's `Best_Lag_ExCOVID`, leaving out the months flagged `Is_COVID` and the 12 months after them. The
  filtered forecast is scaled by exp(slope x shift) from 2026-11 plus the lag. For Auto_Production_YoY_Pct, which is
  already a YoY rate, the shift lowers or raises YoY growth in every month, so the factor compounds:
  exp(2 x slope x shift) from 2026-11 plus the lag plus 12 months. By default only families whose lag survives the
  EDA checks are adjusted.

Without filters the accuracy view shows `backtest_metrics.csv`. With filters it recomputes WAPE and bias from
`backtest_predictions.parquet` (`f_<model>` vs `y`) on the filtered rows and says so.

At quarterly or yearly granularity the timelines cut periods at the history/forecast boundary and at 2028-05 (for
example the 2026 forecast year holds only 2026-11 and 2026-12). Those partial periods are drawn with open markers at the
middle of the months they cover. The hover header names the quarter or year (`2026-Q4`, `2026`), each hover line gives
the months covered (`2026-11 to 2026-12 (2 months)`), and a caption under the chart lists the partial periods the same
way.

The first page load reads the files in about 2 seconds; after that the frames are cached and pages switch in under
1 second. The app process uses about 0.5 GB of memory.

### Deploying on Streamlit Community Cloud

The app runs on [Streamlit Community Cloud](https://share.streamlit.io) straight from this repository:

1. Push the repository to GitHub (branch `main`).
2. Open [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click `New app` (or `Create app`, then deploy from a GitHub repository).
4. Choose the repository and the branch `main`, and set the main file path to `dashboard/app.py`.
5. Under `Advanced settings`, choose Python 3.10.
6. Click `Deploy`.

Community Cloud installs `dashboard/requirements.txt` (streamlit, plotly, pandas, pyarrow and numpy, pinned to the
versions in `requirements.txt`), because it looks for a requirements file next to the main file first. The app
resolves its data root to the repository root (the parent of `dashboard/`) and reads the committed files under
`data/processed`, `reports` and `outputs`; no pipeline run and no secrets are needed. `outputs/pipeline_manifest.json`
is not committed; the app treats it as optional and no page needs it. The hosted app has no login and anyone with the link can
download the filtered data from the Data download view; the raw data in `student_data/` is public in the repository
anyway. After a push to `main`, Community Cloud redeploys the app. Community Cloud ignores `package.json` and
`scripts/run.mjs` (they are only for local commands) and still installs `dashboard/requirements.txt`.

The deployed app is at [mks-hack-dashboard.streamlit.app](https://mks-hack-dashboard.streamlit.app/). Community Cloud
puts an app to sleep after a period without visitors. If the page says the app has gone to sleep, click
`Yes, get this app back up!` and wait about a minute; nothing needs rebuilding. The workflow
`.github/workflows/keep_alive.yml` runs every 6 hours (and on demand from the Actions tab). It opens the app in headless
Chromium with Playwright and clicks the wake-up button if it is shown; it does not fail when the app is already awake.
GitHub turns off scheduled workflows in a repository with no activity for 60 days; re-enable it from the Actions tab.

## Tests

```bash
npm test                # .venv/bin/python -m pytest -q: 202 tests (7 of them skipped on Windows), unit tests on small synthetic data plus the dashboard and npm runner tests, about 45 seconds
npm run test-slow       # .venv/bin/python -m pytest -q -m slow: 36 real-data parity tests, about 3 minutes, about 2 GB of memory
npm run test-dashboard  # the 47 dashboard data and app tests on the real files, about 40 seconds
```

`npm test` is short for `npm run test`. `make test`, `make test-slow` and `make test-dashboard` run the same commands
on Linux and macOS. Extra pytest options go after `--`, for example `npm test -- -k quality`.

### Reading the test output

A passing `npm test` looks like this:

```text
........................................................................ [ 35%]
........................................................................ [ 71%]
..........................................................               [100%]
202 passed, 36 deselected in 50.00s
```

- Each `.` is one test that passed. The percentage on the right is how far the run has got.
- Other letters in place of a dot: `s` is a skipped test (the reason shows with `npm test -- -rs`), `F` a failed test
  and `E` an error while setting a test up. Failures and errors are printed in full after the dots.
- `202 passed`: every test that ran passed.
- `36 deselected`: the 36 slow real-data tests were left out on purpose, because `pytest.ini` deselects the tests
  marked `slow` by default. They are not failures. Run them with `npm run test-slow`, which reports
  `36 passed, 202 deselected` (the fast tests are left out the other way round).
- A line such as `4 warnings` means the tests passed but some code printed a warning; the warnings are listed above the
  last line. The suite currently runs without warnings.
- Any `failed` or `error` count in the last line means something is wrong; the exit code is then not 0.

After a fresh clone or unzip `npm run test-slow` shows `s` for the parity tests until the feature tables exist, because
`features_train.parquet` and `features_pc_uplift.parquet` are not in the repository. Run `npm run pipeline` (or only
`npm run pipeline -- --stages features --inputs-root .`) first, see
[Files not in the repository](#files-not-in-the-repository).

### What the tests cover

`pytest.ini` deselects the tests marked `slow` by default. The dashboard tests marked `dashboard` read the workspace
files (skipped with a reason when a file is missing) and also run in `npm test`. `tests/test_dashboard_app.py`
renders every page headless with `streamlit.testing.v1.AppTest`. `tests/test_npm_runner.py` checks the npm scripts and
the commands `scripts/run.mjs` builds for each target and OS; it is skipped with a reason when `node` is not on the
PATH.

The slow tests write only to pytest temporary folders. `tests/test_parity_stages.py` runs clean, eda and features and
compares every table with the files in `data/processed` and `reports`. `tests/test_parity_model.py` runs the model stage
in fast mode and the notebook code through `.agents/tasks/task-modeling-notebook/dev_run.py` with `DEV_FAST=1`, one after
the other, and checks that the submission and quantile files are byte-identical and the backtest tables equal.
`.agents/tasks/` holds local task records and is not in the repository (it is in `.gitignore`), so in a fresh clone or
the source zip this test is skipped with the reason "dev_run.py not found". The
slow tests have been run on Linux only; on Windows they are expected to work (the package, the notebook code and
`dev_run.py` write LF files and avoid Unix-only modules) but have not been run there.

## Troubleshooting

- matplotlib warns that its config folder is not writable: set `MPLCONFIGDIR` to a writable folder (`/tmp/mpl`, or
  `%TEMP%\mpl` on Windows).
- ``The virtual environment is missing. Run `npm run setup` first.``: the npm scripts need `.venv/`. Run
  `npm run setup` from the workspace root.
- `No Python interpreter found` from `npm run setup`: install Python 3.10 from python.org (on Windows with the `py`
  launcher), open a new terminal, and run it again, or set `CELERIS_PYTHON` to the interpreter path. Any other Python 3
  or [uv](https://docs.astral.sh/uv/getting-started/installation/) is also enough, because setup then downloads 3.10.
- `uv could not create .venv/ with Python 3.10` from `npm run setup`: uv needs internet access to download Python
  3.10 (and pip needs it to install uv). Setup then made `.venv/` with the other Python and warned. Connect and run
  `npm run setup -- --recreate`, or install Python 3.10. Behind a proxy, set `HTTPS_PROXY` before running setup.
- `Warning: .venv/ uses Python 3.x, but requirements.txt is pinned for Python 3.10`: the existing `.venv/` was made
  with another version. Run `npm run setup -- --recreate`.
- `npm run setup -- --recreate` ends with `The previous .venv/ (Python 3.10) was put back unchanged`: uv could not
  download Python 3.10 (no internet access?), so your old `.venv/` was kept. It still works; run the command again
  when you are online if you want a fresh one.
- `.venv-recreate-old ... is left from an earlier setup --recreate`: a `--recreate` was interrupted. If `.venv/` is
  missing or broken, rename `.venv-recreate-old` back to `.venv`; otherwise delete `.venv-recreate-old`.
- Windows: typing `python` opens the Microsoft Store, or `npm run setup` picks an unexpected Python. That `python` is the
  Store alias. Install Python 3.10 from python.org with the `py` launcher (setup tries `py -3.10` first), or turn off
  the `python.exe` and `python3.exe` entries under Settings > Apps > Advanced app settings > App execution aliases.
- Windows PowerShell says running `npm.ps1` is disabled on this system: run `npm.cmd run setup` (and `npm.cmd` for
  the other commands), use cmd, or allow local scripts for your user once with
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
- The npm scripts remove `PYTHONPATH` from the environment of the Python they start, because a global `PYTHONPATH`
  (for example from ROS) would shadow the packages in `.venv/` and break pytest. Your own shell settings are not
  changed. If you call `.venv/bin/python` directly, clear it yourself (`env -u PYTHONPATH ...` on Linux,
  `$env:PYTHONPATH = ""` in PowerShell, `set PYTHONPATH=` in cmd).
- The dashboard shows `Missing pipeline outputs under <root>: ...` and stops: the named files are not under the data
  root. Run `npm run pipeline` (or point `--root` / `DASHBOARD_ROOT` at an `--out-root` that has them).
- The Data health page shows a note instead of the check status: run `npm run quality` (or `make quality`).
- `RUN_EXPERIMENTS` set to true in a model config raises `NotImplementedError`: the package ports only the
  `RUN_EXPERIMENTS = False` path. The experiment refits run only in `notebooks/05_modeling.ipynb`.
- `error: --mode fast with the model stage would overwrite the published submission`: a fast run that includes the
  model stage refuses the workspace root as `--out-root`. Pass `--out-root /tmp/celeris_fast` or use
  `npm run pipeline-fast` (`make pipeline-fast`).

## Project layout

| Path | What it holds |
| --- | --- |
| [`README.md`](../README.md) | The short setup and launch guide |
| `docs/USAGE.md` | This reference |
| [`Project_report.md`](../Project_report.md) | The project report: data cleaning, analysis, feature engineering, modelling and the pipeline |
| `problem.md`, `Problem_Statement_Extended.pdf` | The problem statement |
| `package.json`, `scripts/run.mjs` | The npm scripts (`npm run setup`, `pipeline`, `pipeline-fast`, `quality`, `test`, `test-slow`, `test-dashboard`, `dashboard`) for Windows, macOS and Linux, and the Node runner they call (no npm dependencies) |
| `Makefile` | The same targets as make targets for Linux and macOS |
| `.gitattributes` | Line endings: LF for text files on every OS; CSV, parquet, PDF and image files kept byte for byte (the raw CSVs use CRLF) |
| `requirements.txt`, `pytest.ini` | Pinned Python packages; pytest settings and markers |
| `student_data/` | Raw competition CSVs (read-only): train, sku_master, inventory_stockouts, macro_indicators, events_calendar, test, sample_submission |
| `notebooks/` | `audit.ipynb`, `02_cleaning`, `03_eda`, `04_features`, `05_modeling`: the documented analysis |
| `celeris_forecast/` | The pipeline package: `clean.py`, `eda.py`, `features.py`, `model.py`, `quality.py`, `manifest.py`, `cli.py`, `configs/r5_level.json` |
| `dashboard/` | Streamlit dashboard: `app.py` (entry point), `requirements.txt` (dashboard-only packages for Streamlit Community Cloud), `data.py` (loaders and filters), `context.py` (cached loaders, sidebar), `charts.py`, `views/` (one module per view) |
| `tests/` | Fast unit tests and slow parity tests (pytest) |
| `data/processed/` | Cleaned tables, feature tables and backtest predictions (`features_train.parquet` and `features_pc_uplift.parquet` are not committed, see [Files not in the repository](#files-not-in-the-repository)) |
| `reports/` | CSV tables per step (`audit`, `cleaning`, `eda`, `features`, `modeling`); `data_quality.json` and `data_quality_checks.csv` (committed, rebuilt by `npm run quality` or a pipeline run) |
| `outputs/` | `submission.csv`, `forecast_quantiles.csv`, `runs/<run_id>/` (without `backtest_predictions.parquet` in the repository) and `runs/run_log.csv`; `pipeline_manifest.json` after a pipeline run |
| git branch `r6-origins` (local only, not pushed) | The `r6_origins` experiment (monthly origins), not adopted; its run folder `outputs/runs/r6_origins/` is on that branch, its line in `outputs/runs/run_log.csv` is on `main` |

## Outputs

Paths are relative to `--out-root`.

| Path | Stage | Content |
| --- | --- | --- |
| `data/processed/clean_monthly.parquet` | clean | Monthly demand grid per SKU and region, 2019-01 to 2026-10, with flags |
| `data/processed/sku_master_clean.parquet`, `stockouts_clean.parquet`, `macro_clean.parquet`, `events_clean.parquet`, `events_monthly.parquet` | clean | Cleaned reference tables |
| `data/processed/anomaly_register.csv` | clean | One row per changed or flagged raw value |
| `reports/cleaning/cleaning_summary.csv` | clean | The 35 data issues with rows affected and the action taken |
| `reports/eda/*.csv` (7 files) | eda | Seasonal indices, intermittency, powertrain trend, macro lags, launch curves |
| `data/processed/series_profile.parquet` | eda | One row per series with class, history and lifecycle facts |
| `data/processed/features_train.parquet`, `features_test.parquet`, `features_pc_uplift.parquet` | features | Feature tables |
| `data/processed/cold_start_base.csv` | features | Launch levels of the three planned new SKUs |
| `reports/features/feature_dictionary.csv`, `origin_summary.csv` | features | Column list with groups, rows per origin |
| `outputs/runs/<run_id>/` | model | `submission.csv`, `forecast_quantiles.csv`, `backtest_metrics.csv`, `experiments.csv`, `gbm_fits.csv`, `backtest_predictions.parquet`, `settings.json` (options, choices and metrics of the run) |
| `outputs/runs/run_log.csv` | model | One line per run with its metrics |
| `outputs/submission.csv` | model | Date, SKU_ID, Region, Units_Sold_Forecast in test.csv order (copy of the published run) |
| `outputs/forecast_quantiles.csv` | model | P10, P50, P90 per test row |
| `reports/modeling/backtest_metrics.csv`, `experiments.csv`, `gbm_fits.csv` | model | WAPE and bias per model, fold and group; experiment decisions; LightGBM fits |
| `data/processed/backtest_predictions.parquet` | model | Backtest forecasts of every model per scored row |
| `reports/data_quality.json` | every run, `npm run quality` | Raw input checksums, the issues, anomaly counts, table shapes and every runtime check with an overall status (fields documented in `celeris_forecast/quality.py`) |
| `reports/data_quality_checks.csv` | every run, `npm run quality` | The checks as a flat table |
| `outputs/pipeline_manifest.json` | every run | Stages run with timings, memory and files written, versions, git commit and dirty flag, headline metrics with the mode and finish time of the run that produced them, and pointers to the files above (fields documented in `celeris_forecast/manifest.py`) |

The model stage copies its run folder to the default paths (`outputs/`, `reports/modeling/`,
`data/processed/backtest_predictions.parquet`) only when `PUBLISH` is true in the config and the run finished.

## Notebooks and the package

The notebooks are the documented analysis: every step has its purpose, result and decision next to the code. The package
holds the same logic for repeatable runs, ported from the notebook code cells without charts and display tables; the
notebook asserts are kept as runtime checks and recorded in `reports/data_quality.json`. The model stage ports the
production path of `05_modeling` (`RUN_EXPERIMENTS = False` with the `r5_level` settings); the experiment refits stay in
the notebook. The parity tests check that the package and the notebooks agree. If a notebook changes, port the change to
the package and run `npm run test-slow`.
