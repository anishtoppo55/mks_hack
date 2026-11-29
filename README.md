# Celeris Automobili Industrial: monthly demand forecast

This project forecasts the monthly demand (`Units_Sold`) of every SKU and region for the 19 months from 2026-11 to
2028-05. It cleans the raw sales history, builds features, trains one global LightGBM model with business rules
(run `r5_level`), and shows the history, forecast and backtest in a Streamlit dashboard.

- The final submission is `outputs/submission.csv` (md5 `5f03b9b3050d859ce78e06c6ed6dbbd4`), with P10 / P50 / P90
  bands in `outputs/forecast_quantiles.csv`.
- [Project_report.md](Project_report.md) explains the method.
- [docs/USAGE.md](docs/USAGE.md) has every option, the make commands, the notebooks, troubleshooting and the full list
  of outputs.

**Live demo:** [mks-hack-dashboard.streamlit.app](https://mks-hack-dashboard.streamlit.app/)

If the page says the app has gone to sleep, click `Yes, get this app back up!` and wait about a minute. Nothing needs
rebuilding. If the live app is not reachable, run the dashboard locally with the setup steps below (from a clone or
the source zip). A scheduled GitHub Actions workflow (`.github/workflows/keep_alive.yml`) opens the app every 6 hours
to keep it awake; GitHub turns off scheduled workflows in a repository with no activity for 60 days.

## 1. Install the prerequisites

| Tool | Windows | macOS | Linux |
| --- | --- | --- | --- |
| Git (only to clone; not needed with the zip) | [git-scm.com](https://git-scm.com/downloads) | `brew install git` | `sudo apt install git` |
| Node.js 18 or newer | [nodejs.org](https://nodejs.org/) (LTS) | [nodejs.org](https://nodejs.org/) or `brew install node` | [nodejs.org](https://nodejs.org/) or your package manager |
| Python 3.10 (recommended; any Python 3.8 or newer is enough, see below) | [python.org](https://www.python.org/downloads/) 3.10.x, tick the `py` launcher option | `brew install python@3.10` | `sudo apt install python3.10 python3.10-venv` |

**Install Node.js and npm.** npm comes with Node.js, so one install gives you both.

- Windows: `winget install OpenJS.NodeJS.LTS`, or the LTS installer from [nodejs.org](https://nodejs.org/en/download).
- macOS: `brew install node`, or the installer from [nodejs.org](https://nodejs.org/en/download).
- Linux: the binaries from [nodejs.org](https://nodejs.org/en/download), or [nvm](https://github.com/nvm-sh/nvm) with
  `nvm install --lts`. Distribution packages (`sudo apt install nodejs npm`) can be older than 18, so check the version.

**Install uv (optional, recommended).** [uv](https://docs.astral.sh/uv/getting-started/installation/) is only used
when Python 3.10 is not installed. If `uv` is on your PATH, `npm run setup` uses it directly. If not, setup installs a
copy of uv with your other Python, which needs that Python and one more download. Install uv yourself if you have no
Python at all, or to skip that step.

- Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`, or
  `winget install --id=astral-sh.uv -e`.
- macOS and Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`, or `brew install uv`.
- Any OS with Python: `pip install uv`.

Open a new terminal after installing, so the new commands are on your PATH. Then check them:

```bash
git --version          # only if you clone
node --version         # v18 or newer
npm --version
uv --version           # only if you installed uv
py -3.10 --version     # Windows
python3.10 --version   # macOS and Linux
```

If you only have another Python version (for example 3.12), you do not need to install 3.10 yourself.
`npm run setup` then downloads Python 3.10 for `.venv/` through [uv](https://docs.astral.sh/uv/) (needs internet
access the first time).

## 2. Get the code and set it up

The commands below are the same in PowerShell, cmd, and macOS or Linux terminals. Get the code in one of two ways.

**From the source zip** (`mks_hack_source.zip`): unzip it, then open a terminal in the unzipped `mks_hack` folder.
On Windows, right-click the zip, choose `Extract All`, and open the `mks_hack` folder in a terminal. On macOS or
Linux:

```bash
unzip mks_hack_source.zip
cd mks_hack
npm run setup
```

**With Git:**

```bash
git clone https://github.com/anishtoppo55/mks_hack.git celeris-forecast
cd celeris-forecast
npm run setup
```

The zip holds the same files as the repository, so every step below is the same for both.

`npm run setup` creates the Python environment `.venv/` with Python 3.10 and installs `requirements.txt` (a few
minutes the first time). You do not need `npm install`, because the npm scripts have no dependencies. It looks for
Python 3.10 first (`py -3.10` on Windows, `python3.10` on macOS and Linux). If there is none, it uses uv to download
Python 3.10: the `uv` command if you have it, or else a pinned uv release that it installs with your other Python into
a temporary `.uv-bootstrap/` folder and deletes afterwards. Your system Python packages are not changed. At the end it
prints which Python `.venv/` uses, for example `.venv/ uses .../.venv/bin/python (Python 3.10)`.

Setup options:

- `npm run setup -- --recreate` builds `.venv/` again, for example when it was made with another Python version
  (setup warns about that). The old `.venv/` is kept as `.venv-recreate-old/` until the new one is created and is put
  back if the rebuild fails, so a `--recreate` without internet access leaves a working `.venv/` in place.
- `npm run setup -- --no-download` (or the environment variable `CELERIS_NO_DOWNLOAD=1`) never downloads; without
  Python 3.10 it uses the Python it found, with a warning.
- Set `CELERIS_PYTHON` to the full path of an interpreter to use exactly that one.

To activate `.venv/` in your terminal, run `source .venv/bin/activate` on macOS and Linux, `.venv\Scripts\Activate.ps1`
in Windows PowerShell or `.venv\Scripts\activate.bat` in Windows cmd. The npm commands do not need this; it is only for
running `python`, `pytest` or `jupyter` yourself.

Check the setup with the fast tests (about 45 seconds):

```bash
npm test
```

It should end with `202 passed, 36 deselected`. The 36 deselected tests are the slow tests, skipped on purpose. Run
them with `npm run test-slow`. On Windows it ends with `195 passed, 7 skipped, 36 deselected`: 7 setup tests use small
shell scripts as fake Python interpreters and only run on macOS and Linux.

## 3. Launch the dashboard

```bash
npm run dashboard
```

Open [http://localhost:8501](http://localhost:8501) in a browser. Stop the server with Ctrl+C. To use another port,
run `npm run dashboard -- --port 8600`.

The repository already holds the cleaned data and the published forecast, so the dashboard works right after setup.
`npm run quality` rebuilds the data-quality report shown on the Data health page (optional, a few seconds).

## 4. Rebuild the forecast (optional)

```bash
npm run pipeline-fast   # quick check, about 1.5 minutes, writes to a temp folder only
npm run pipeline        # full rebuild from student_data/, about 20 minutes and about 3 GB of free memory
```

`npm run pipeline` overwrites the files in `data/processed`, `reports` and `outputs`, and reproduces
`outputs/submission.csv`. It also creates the large files that are not in git (`features_train.parquet`,
`features_pc_uplift.parquet` and `outputs/runs/*/backtest_predictions.parquet`). The dashboard does not need them.

## 5. Deploy the dashboard (optional)

1. Push the repository to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), create a new app from the repository, branch `main`.
3. Set the main file path to `dashboard/app.py` and choose Python 3.10 under `Advanced settings`.
4. Click `Deploy`.

Streamlit Community Cloud installs `dashboard/requirements.txt` and ignores `package.json`. No secrets are needed.

## Commands

| Command | What it does |
| --- | --- |
| `npm run setup` | Create `.venv/` with Python 3.10 (downloaded if needed) and install the Python packages |
| `npm test` | Fast tests |
| `npm run test-slow` | Slow real-data tests (about 3 minutes) |
| `npm run test-dashboard` | Dashboard tests only |
| `npm run quality` | Rebuild the data-quality report |
| `npm run dashboard` | Start the dashboard on [http://localhost:8501](http://localhost:8501) |
| `npm run pipeline-fast` | Quick pipeline check into a temp folder |
| `npm run pipeline` | Full pipeline rebuild |

Put extra options after `--`, for example `npm run dashboard -- --port 8600`. On Linux and macOS, `make <target>`
runs the same targets. See [docs/USAGE.md](docs/USAGE.md#commands-and-options) for all options.

## Common problems

- **PowerShell says running `npm.ps1` is disabled:** use `npm.cmd` instead of `npm` (for example `npm.cmd run setup`),
  or use cmd.
- **`No Python interpreter found`:** install Python 3.10 (or any Python 3, or uv), open a new terminal and run
  `npm run setup` again. You can also set `CELERIS_PYTHON` to the full path of a Python 3.10 interpreter.
- **`uv could not create .venv/ with Python 3.10`:** the download needs internet access. Setup then falls back to the
  Python it found and warns. Connect and run `npm run setup -- --recreate`, or install Python 3.10.
- **Warning that `.venv/` uses another Python version:** run `npm run setup -- --recreate`.
- **`The virtual environment is missing`:** run `npm run setup` first.

More fixes are in [docs/USAGE.md](docs/USAGE.md#troubleshooting).

## Project layout

| Path | What it holds |
| --- | --- |
| `student_data/` | Raw competition CSVs (read-only) |
| `notebooks/` | The documented analysis: audit, cleaning, EDA, features, modelling |
| `celeris_forecast/` | The pipeline package behind `npm run pipeline` |
| `dashboard/` | The Streamlit app (`app.py` is the entry point) |
| `tests/` | Fast and slow tests (pytest) |
| `data/processed/`, `reports/`, `outputs/` | Cleaned tables, reports, the forecast and the submission |
| `package.json`, `scripts/run.mjs`, `Makefile` | The commands for every OS |
| `docs/USAGE.md` | The detailed reference |
| `Project_report.md` | The method write-up |
