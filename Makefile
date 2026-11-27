# One-command targets for the Celeris forecast pipeline. Run from the workspace root.
# The same targets work on every OS (Windows included) with `npm run <target>` (package.json, scripts/run.mjs).
#   make setup           create .venv/ (Python 3.10) if missing and install requirements.txt
#   make pipeline        full run of all stages into data/processed, reports and outputs (about 20 minutes;
#                        overwrites the files there)
#   make pipeline-fast   all stages with the fast model (ROUND_GRID [10, 20]) into OUT (default /tmp/celeris_fast)
#                        (refused when OUT is the workspace root, so the published submission is never replaced)
#   make quality         rebuild reports/data_quality.json from the files under QUALITY_ROOT (default: workspace)
#   make test            unit tests on synthetic data plus the dashboard tests (about 45 seconds)
#   make test-slow       real-data integration and parity tests (several minutes, about 2 GB of memory)
#   make dashboard       start the Streamlit dashboard on http://localhost:PORT (default 8501), bound to ADDRESS
#                        (default localhost, so only this machine can open it; ADDRESS=0.0.0.0 shares it on the
#                        network with no login); set DASHBOARD_ROOT to read the pipeline outputs of another out-root
#                        (passed as CELERIS_DASHBOARD_ROOT)
#   make test-dashboard  dashboard data and app tests on the real workspace files (about 40 seconds)
# Extra CLI options can be passed with ARGS, for example: make pipeline ARGS="--stages model"

PY := .venv/bin/python
OUT ?= /tmp/celeris_fast
QUALITY_ROOT ?= .
ARGS ?=
PORT ?= 8501
ADDRESS ?= localhost
DASHBOARD_ROOT ?=

.PHONY: setup pipeline pipeline-fast quality test test-slow dashboard test-dashboard

setup:
	test -x $(PY) || (command -v python3.10 >/dev/null && python3.10 -m venv .venv || python3 -m venv .venv)
	$(PY) -m pip install -r requirements.txt

pipeline:
	$(PY) -m celeris_forecast run $(ARGS)

pipeline-fast:
	$(PY) -m celeris_forecast run --mode fast --out-root $(OUT) $(ARGS)

quality:
	$(PY) -m celeris_forecast quality --out-root $(QUALITY_ROOT)

test:
	$(PY) -m pytest -q

test-slow:
	$(PY) -m pytest -q -m slow

dashboard:
	$(if $(DASHBOARD_ROOT),CELERIS_DASHBOARD_ROOT=$(DASHBOARD_ROOT) )$(PY) -m streamlit run dashboard/app.py --server.address $(ADDRESS) --server.port $(PORT) --server.headless true

test-dashboard:
	$(PY) -m pytest -q -m dashboard tests/test_dashboard_data.py tests/test_dashboard_app.py
