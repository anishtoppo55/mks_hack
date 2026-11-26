"""Cached loaders, the shared sidebar filters and the per-rerun context handed to every view."""
import datetime as _dt
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard import analysis
from dashboard import data as d

CTX_KEY = "_dashboard_ctx"
# sidebar widget key -> Filters field, in cascade order
FILTER_KEYS = {
    "f_families": ("families", "Product family"),
    "f_skus": ("skus", "SKU"),
    "f_regions": ("regions", "Region"),
    "f_channels": ("channels", "Sales channel"),
    "f_customers": ("customers", "Customer"),
}
# files whose timestamps the sidebar lists
STAMP_FILES = ["clean_monthly", "anomaly_register", "forecast_quantiles", "submission", "backtest_metrics", "run_log",
               "data_quality"]


# cached loaders (keyed by the data root so another root reloads)


@st.cache_data(show_spinner="Loading history")
def history(root: str) -> pd.DataFrame:
    return d.load_history(root)


@st.cache_data(show_spinner="Loading history flags")
def history_flags(root: str) -> pd.DataFrame:
    return d.load_history_flags(root)


@st.cache_data(show_spinner="Loading forecast")
def forecast(root: str) -> pd.DataFrame:
    """Forecast quantiles with revenue at 2026 prices."""
    f = d.load_forecast(root)
    out = d.forecast_revenue(f, d.price_reference(history(root)), sku_master(root))
    out.attrs.update(f.attrs)
    return out


@st.cache_data(show_spinner=False)
def keys(root: str) -> pd.DataFrame:
    return d.series_keys(history(root), forecast(root))


@st.cache_data(show_spinner=False)
def timeline(root: str, filters: d.Filters, freq: str) -> pd.DataFrame:
    """History + forecast timeline for the filters at a granularity (MS, QS, YS)."""
    return d.timeline(history(root), forecast(root), filters, freq, keys=keys(root))


@st.cache_data(show_spinner="Loading backtest predictions")
def backtest(root: str) -> pd.DataFrame:
    return d.load_backtest(root)


@st.cache_data(show_spinner="Loading anomaly register")
def anomalies(root: str) -> pd.DataFrame:
    return d.load_anomalies(root)


@st.cache_data(show_spinner=False)
def series_profile(root: str) -> pd.DataFrame:
    return d.load_series_profile(root)


@st.cache_data(show_spinner=False)
def sku_master(root: str) -> pd.DataFrame:
    return d.load_sku_master(root)


@st.cache_data(show_spinner=False)
def metrics(root: str) -> pd.DataFrame:
    return d.load_metrics(root)


@st.cache_data(show_spinner=False)
def run_log(root: str) -> pd.DataFrame:
    return d.load_run_log(root)


@st.cache_data(show_spinner=False)
def settings(root: str) -> dict:
    return d.load_settings(root)


@st.cache_data(show_spinner=False)
def stockouts(root: str) -> pd.DataFrame:
    return d.load_stockouts(root)


@st.cache_data(show_spinner=False)
def macro(root: str) -> pd.DataFrame:
    return d.load_macro(root)


@st.cache_data(show_spinner=False)
def macro_lags(root: str) -> pd.DataFrame:
    return d.load_macro_lags(root)


@st.cache_data(show_spinner=False)
def macro_best_lag(root: str) -> pd.DataFrame:
    return d.load_macro_best_lag(root)


@st.cache_data(show_spinner=False)
def cold_start(root: str) -> pd.DataFrame:
    return d.load_cold_start(root)


@st.cache_data(show_spinner="Computing family YoY growth")
def family_yoy(root: str) -> pd.DataFrame:
    return analysis.family_yoy(history(root))


@st.cache_data(show_spinner=False)
def covid_months(root: str) -> pd.DatetimeIndex:
    return analysis.covid_months(history(root))


@st.cache_data(show_spinner="Fitting macro sensitivity")
def sensitivity(root: str, indicator: str) -> pd.DataFrame:
    """Per-family slope of log YoY demand on the indicator at its ex-COVID best lag (COVID months left out)."""
    return analysis.macro_sensitivity(family_yoy(root), macro(root), macro_best_lag(root), indicator,
                                      covid_months(root))


@st.cache_data(show_spinner="Building the exception list")
def exceptions(root: str, thresholds: tuple) -> pd.DataFrame:
    """Planner exception list for all forecast series; thresholds as a tuple of (name, value) pairs."""
    return analysis.series_exceptions(forecast(root), history(root), series_profile(root), sku_master(root),
                                      backtest(root), anomalies(root), dict(thresholds))


@st.cache_data(show_spinner=False)
def table(name: str, root: str) -> pd.DataFrame:
    """Any required CSV from dashboard.data.FILES."""
    return d.read_csv(name, root)


@st.cache_data(show_spinner=False)
def optional_json(name: str, root: str, mtime: float):
    return d.load_optional_json(name, root)


@dataclass
class Context:
    """What every view needs: the data root, the active filters and accessors for the cached frames."""

    root: str
    filters: d.Filters
    keys: pd.DataFrame
    _memo: dict = field(default_factory=dict, repr=False)

    def frame(self, name: str):
        """Cached frame by name (history, history_flags, forecast, backtest, anomalies, series_profile, ...)."""
        if name not in self._memo:
            self._memo[name] = globals()[name](self.root)
        return self._memo[name]

    def table(self, name: str) -> pd.DataFrame:
        return table(name, self.root)

    def timeline(self, freq: str = "MS") -> pd.DataFrame:
        return timeline(self.root, self.filters, freq)

    def filtered(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the shared sidebar filters to any frame with series columns."""
        return d.apply_filters(df, self.filters, self.keys)

    def optional_json(self, name: str):
        p = d.path(name, self.root)
        return optional_json(name, self.root, p.stat().st_mtime if p.exists() else 0.0)

    def run(self) -> pd.Series:
        """run_log.csv row of the published run named in r5_level/settings.json (last row with that run_id)."""
        log = self.frame("run_log")
        run_id = self.frame("settings").get("run_id", "r5_level")
        rows = log[log["run_id"] == run_id]
        return (rows if len(rows) else log).iloc[-1]


def _reset_filters():
    for k in FILTER_KEYS:
        st.session_state[k] = []


def _stamp(p: Path) -> str:
    return _dt.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M") if p.exists() else "missing"


def sidebar(root: str, k: pd.DataFrame) -> d.Filters:
    """Draw the shared cascading filters and return the active Filters."""
    st.sidebar.header("Filters")
    for key in FILTER_KEYS:
        st.session_state.setdefault(key, [])
    selected = {}
    for key, (attr, label) in FILTER_KEYS.items():
        current = d.Filters(**{a: tuple(v) for a, v in selected.items()})
        options = d.filter_options(k, None, current)[attr]
        # drop selections that the filters above no longer allow, before the widget is drawn
        kept = [v for v in st.session_state[key] if v in options]
        if kept != list(st.session_state[key]):
            st.session_state[key] = kept
        selected[attr] = st.sidebar.multiselect(label, options, key=key, placeholder="All")
    st.sidebar.button("Reset filters", on_click=_reset_filters, width="stretch")

    st.sidebar.divider()
    st.sidebar.caption(f"Data root: `{root}`")
    try:
        run_id = settings(root).get("run_id", "?")
    except FileNotFoundError:
        run_id = "settings.json missing"
    st.sidebar.caption(f"Model run: `{run_id}`")
    with st.sidebar.expander("File timestamps"):
        st.dataframe(
            pd.DataFrame({"File": [d.FILES[n] for n in STAMP_FILES],
                          "Modified": [_stamp(d.path(n, root)) for n in STAMP_FILES]}),
            hide_index=True, width="stretch",
        )
    return d.Filters(**{a: tuple(v) for a, v in selected.items()})


def build() -> Context:
    """Build the context for this rerun (sidebar included) and store it for the page script."""
    root = str(d.data_root())
    k = keys(root)
    ctx = Context(root=root, filters=sidebar(root, k), keys=k)
    st.session_state[CTX_KEY] = ctx
    return ctx


def current() -> Context:
    """Context built by app.py in this rerun."""
    return st.session_state[CTX_KEY]
