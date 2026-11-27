"""Celeris demand dashboard: training-data and prediction parts with shared filters.

Run from the workspace root: `npm run dashboard`, `make dashboard` or `.venv/bin/streamlit run dashboard/app.py`.
Reads the pipeline outputs under CELERIS_DASHBOARD_ROOT (default: the workspace root).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from dashboard import context  # noqa: E402
from dashboard import data as d  # noqa: E402

VIEWS = Path(__file__).resolve().parent / "views"

st.set_page_config(page_title="Celeris demand dashboard", layout="wide")

PAGES = {
    "Training data (2019-01 to 2026-10)": [
        st.Page(VIEWS / "overview_training.py", title="Executive overview: history", url_path="overview-history",
                default=True),
        st.Page(VIEWS / "data_health.py", title="Data health", url_path="data-health"),
        st.Page(VIEWS / "demand_explorer.py", title="Demand explorer", url_path="demand-explorer"),
        st.Page(VIEWS / "anomaly_monitor.py", title="Anomaly monitor", url_path="anomaly-monitor"),
        st.Page(VIEWS / "macro_lags.py", title="Macro lead/lag", url_path="macro-lead-lag"),
        st.Page(VIEWS / "stockouts.py", title="Stockouts and lost sales", url_path="stockouts"),
    ],
    "Prediction (2026-11 to 2028-05)": [
        st.Page(VIEWS / "overview_prediction.py", title="Executive overview: forecast", url_path="overview-forecast"),
        st.Page(VIEWS / "forecast_accuracy.py", title="Forecast & accuracy", url_path="forecast-accuracy"),
        st.Page(VIEWS / "what_if.py", title="What-if: macro shift", url_path="what-if"),
        st.Page(VIEWS / "procurement.py", title="Procurement plan (P90)", url_path="procurement"),
        st.Page(VIEWS / "lifecycle.py", title="Lifecycle: EOL and launches", url_path="lifecycle"),
        st.Page(VIEWS / "exceptions.py", title="Planner exception list", url_path="exceptions"),
    ],
    "Export": [
        st.Page(VIEWS / "downloads.py", title="Data download", url_path="download"),
    ],
}

page = st.navigation(PAGES, expanded=True)

missing = [d.FILES[n] for n, ok in d.available().items() if not ok and n not in d.OPTIONAL]
if missing:
    st.error(f"Missing pipeline outputs under {d.data_root()}: " + ", ".join(missing)
             + f". Run `npm run pipeline` (or `make pipeline`) or set {d.ENV_ROOT} to a folder that holds them.")
    st.stop()

context.build()
page.run()
