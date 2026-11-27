"""Dashboard app: AppTest renders of every page on the real workspace files, filters and the shared chart helper."""
import json
from pathlib import Path

import pandas as pd
import pytest

from dashboard import charts
from dashboard import data as d

APP = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")
TIMEOUT = 120
# page script -> (title, a metric label or info text expected on the unfiltered page)
PAGES = {
    "views/overview_training.py": ("Executive overview", "Demand (unconstrained), 12 months"),
    "views/data_health.py": ("Data health", "Rows changed or flagged"),
    "views/demand_explorer.py": ("Demand explorer", "SB class"),
    "views/anomaly_monitor.py": ("Anomaly monitor", "Stockout"),
    "views/overview_prediction.py": ("Executive overview", "Forecast P50 (19 months)"),
    "views/forecast_accuracy.py": ("Forecast & accuracy", "WAPE final_round"),
    "views/macro_lags.py": ("Macro lead/lag", "Indicators with a surviving lag"),
    "views/stockouts.py": ("Stockouts and lost sales", "Lost units"),
    "views/what_if.py": ("What-if: macro shift", "Adjusted P50 (19 months)"),
    "views/procurement.py": ("Procurement plan from P90", "P90 to buy (19 months)"),
    "views/lifecycle.py": ("Lifecycle: EOL and launches", "EOL inside the forecast window"),
    "views/exceptions.py": ("Planner exception list", "Series to review"),
}
DOWNLOAD_PAGE = "views/downloads.py"
REQUIRED = [n for n in d.FILES if n not in d.OPTIONAL]


def _need_files():
    missing = [n for n in REQUIRED if not d.path(n).exists()]
    if missing:
        pytest.skip(f"dashboard inputs missing under {d.data_root()}: {', '.join(missing)}; run the pipeline "
                    f"or set {d.ENV_ROOT}")


def _app():
    from streamlit.testing.v1 import AppTest

    _need_files()
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _metric(at, label):
    for m in at.metric:
        if m.label == label:
            return m.value
    raise AssertionError(f"metric {label!r} not on the page: {[m.label for m in at.metric]}")


def _ok(at):
    assert not at.exception, [e.value for e in at.exception]


# chart helper (synthetic)


def test_timeline_figure_marks_forecast_window():
    hist = pd.DataFrame({"Date": pd.date_range("2026-01-01", "2026-10-01", freq="MS"), "Part": "History",
                         "Units_Sold": 9.0, "Units_Demand": 10.0, "Revenue": 100.0})
    fc = pd.DataFrame({"Date": pd.date_range("2026-11-01", "2028-05-01", freq="MS"), "Part": "Forecast",
                       "P10": 5.0, "P50": 10.0, "P90": 20.0, "Revenue_P50": 90.0})
    tl = pd.concat([hist, fc], ignore_index=True)
    fig = charts.timeline_figure(tl, "units")
    names = [t.name for t in fig.data]
    assert {"Units_Demand (unconstrained)", "Units_Sold", "Forecast P50", "P10-P90 band"} <= set(names)
    rect = [s for s in fig.layout.shapes if s.type == "rect"][0]
    assert pd.Timestamp(rect.x0) < d.FORECAST_START <= d.FORECAST_END <= pd.Timestamp(rect.x1)
    assert pd.Timestamp(rect.x0) > d.HISTORY_END
    assert any(s.type == "line" for s in fig.layout.shapes)
    assert any("Forecast" in a.text for a in fig.layout.annotations)
    rev = charts.timeline_figure(tl, "revenue")
    assert [t.name for t in rev.data] == ["Revenue (history)", "Revenue P50 (2026 prices)"]


def test_timeline_figure_marks_partial_periods():
    hist = pd.DataFrame({"Date": pd.date_range("2025-01-01", "2026-10-01", freq="MS"), "Part": "History",
                         "Units_Sold": 9.0, "Units_Demand": 10.0, "Revenue": 100.0})
    fc = pd.DataFrame({"Date": pd.date_range("2026-11-01", "2028-05-01", freq="MS"), "Part": "Forecast",
                       "P10": 5.0, "P50": 10.0, "P90": 20.0, "Revenue_P50": 90.0})
    tl = d.timeline(hist.rename(columns={"Revenue": "Revenue_USD"}), fc, freq="YS")
    fig = charts.timeline_figure(tl, "units")
    p50 = [t for t in fig.data if t.name == "Forecast P50"][0]
    assert list(p50.marker.symbol) == ["circle-open", "circle", "circle-open"]  # 2026 (2 months), 2027, 2028 (5)
    assert list(p50.customdata) == [2, 12, 5]
    assert list(p50.text) == ["2026-11 to 2026-12 (2 months)", "2027-01 to 2027-12 (12 months)",
                              "2028-01 to 2028-05 (5 months)"]
    assert fig.layout.xaxis.hoverformat == "%Y"  # hover header names the year, not the mid-period date
    assert charts.timeline_figure(d.timeline(hist.rename(columns={"Revenue": "Revenue_USD"}), fc, freq="QS"),
                                  "units").layout.xaxis.hoverformat == "%Y-Q%q"
    assert pd.Timestamp(p50.x[0]) > d.HISTORY_END  # first forecast point inside the shaded window
    demand = [t for t in fig.data if t.name.startswith("Units_Demand")][0]
    assert list(demand.marker.symbol) == ["circle", "circle-open"]  # 2025, 2026 (10 months)
    monthly = charts.timeline_figure(d.timeline(hist.rename(columns={"Revenue": "Revenue_USD"}), fc), "units")
    assert all(t.mode is None for t in monthly.data)


# real workspace files


@pytest.mark.dashboard
def test_missing_files_stop_the_app(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv(d.ENV_ROOT, str(tmp_path))
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    _ok(at)
    assert any("missing" in e.value.lower() for e in at.error), [e.value for e in at.error]
    assert not at.get("plotly_chart")


@pytest.mark.dashboard
def test_yearly_timeline_lists_partial_periods():
    at = _app()
    for page, key in (("views/overview_prediction.py", "exec_gran_prediction"), ("views/forecast_accuracy.py",
                                                                                 "acc_gran")):
        at.switch_page(page).run()
        seg = [w for w in at.get("button_group") if w.key == key][0]
        seg.set_value("Yearly").run()
        _ok(at)
        note = [c.value for c in at.caption if c.value.startswith("Partial periods")]
        assert note and "forecast 2026: 2026-11 to 2026-12 (2 months)" in note[0], note
        assert "forecast 2028: 2028-01 to 2028-05 (5 months)" in note[0]
        assert "history 2026: 2026-01 to 2026-10 (10 months)" in note[0]
    seg.set_value("Quarterly").run()
    _ok(at)
    note = [c.value for c in at.caption if c.value.startswith("Partial periods")]
    assert note and "history 2026-Q4: 2026-10 (1 month)" in note[0], note
    assert "forecast 2026-Q4: 2026-11 to 2026-12 (2 months)" in note[0]
    assert "forecast 2028-Q2: 2028-04 to 2028-05 (2 months)" in note[0]


@pytest.mark.dashboard
@pytest.mark.parametrize("key", ["f_channels", "f_customers"])
def test_channel_and_customer_filters_on_every_page(key):
    at = _app()
    ms = at.sidebar.multiselect(key=key)
    ms.select(ms.options[0]).run()
    _ok(at)
    for page in list(PAGES) + [DOWNLOAD_PAGE]:
        at.switch_page(page).run()
        _ok(at)
        assert at.title[0].value == PAGES.get(page, ("Data download",))[0]
        assert any("series that changed channel or customer" in c.value for c in at.caption)

@pytest.mark.dashboard
def test_default_page_renders():
    at = _app()
    assert at.title[0].value == "Executive overview"
    assert _metric(at, "History") == "2019-01 to 2026-10"
    assert len(at.get("plotly_chart")) >= 2
    assert at.sidebar.multiselect(key="f_families").options


@pytest.mark.dashboard
@pytest.mark.parametrize("page", list(PAGES))
def test_every_page_renders(page):
    at = _app()
    at.switch_page(page).run()
    _ok(at)
    title, label = PAGES[page]
    assert at.title[0].value == title
    _metric(at, label)
    assert len(at.get("plotly_chart")) >= 1


@pytest.mark.dashboard
def test_headline_and_model_facts_from_files():
    at = _app()
    at.switch_page("views/overview_prediction.py").run()
    _ok(at)
    total = pd.read_csv(d.path("submission"))["Units_Sold_Forecast"].sum()
    assert total == 2_885_456
    assert _metric(at, "Forecast P50 (19 months)") == f"{total:,.0f}"
    run = d.load_run_log().query("run_id == 'r5_level'").iloc[-1]
    assert _metric(at, "WAPE backtest (pooled 3 folds)") == f"{run['WAPE_backtest']:.1%}"
    assert _metric(at, "Seasonal-naive WAPE backtest") == f"{run['snaive_backtest']:.1%}"


@pytest.mark.dashboard
def test_family_filter_changes_headline_and_persists():
    at = _app()
    at.switch_page("views/overview_prediction.py").run()
    before = _metric(at, "Forecast P50 (19 months)")
    at.sidebar.multiselect(key="f_families").select("Hydraulic Systems").run()
    _ok(at)
    after = _metric(at, "Forecast P50 (19 months)")
    assert after != before
    fc = d.load_forecast()
    assert after == f"{fc.loc[fc['Product_Family'] == 'Hydraulic Systems', 'P50'].sum():,.0f}"
    # SKU options cascade from the family
    assert all(s.startswith("HYD") for s in at.sidebar.multiselect(key="f_skus").options)
    for page in PAGES:
        at.switch_page(page).run()
        _ok(at)
        assert at.sidebar.multiselect(key="f_families").value == ["Hydraulic Systems"]
    at.switch_page("views/forecast_accuracy.py").run()
    assert any("recomputed from" in c.value for c in at.caption)
    at.sidebar.button[0].click().run()
    _ok(at)
    assert at.sidebar.multiselect(key="f_families").value == []


@pytest.mark.dashboard
def test_empty_filter_result_shows_info():
    at = _app()
    # PMP-020 is a cold-start SKU: forecast rows only, no history or register rows
    at.sidebar.multiselect(key="f_skus").select("PMP-020").run()
    for page in ("views/demand_explorer.py", "views/anomaly_monitor.py"):
        at.switch_page(page).run()
        _ok(at)
        assert any("match the filters" in i.value for i in at.info)
    at.switch_page("views/overview_prediction.py").run()
    _ok(at)
    assert _metric(at, "Forecast P50 (19 months)") != "0"


@pytest.mark.dashboard
def test_data_health_quality_report(tmp_path, monkeypatch):
    _need_files()
    if not d.path("data_quality").exists():
        at = _app()
        at.switch_page("views/data_health.py").run()
        assert any("make quality" in i.value for i in at.info)
    # a data root with a data_quality.json: links to the real folders plus a small report
    try:
        for top in ("data", "outputs"):
            (tmp_path / top).symlink_to(d.ROOT / top, target_is_directory=True)
        (tmp_path / "reports").mkdir()
        for sub in (d.ROOT / "reports").iterdir():
            if sub.is_dir():
                (tmp_path / "reports" / sub.name).symlink_to(sub, target_is_directory=True)
    except OSError as exc:  # Windows without admin rights or Developer Mode
        pytest.skip(f"symlinks not permitted: {exc}")
    report = {"status": "fail", "generated_at": "2026-11-26T10:00:00", "counts": {"checks": 2, "failed": 1},
              "checks": [{"stage": "clean", "name": "a", "passed": True},
                         {"stage": "quality", "name": "b check", "passed": False}]}
    (tmp_path / "reports" / "data_quality.json").write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setenv(d.ENV_ROOT, str(tmp_path))
    at = _app()
    at.switch_page("views/data_health.py").run()
    _ok(at)
    assert _metric(at, "Data-quality status") == "FAIL"
    assert _metric(at, "Failed checks") == "1"


@pytest.mark.dashboard
def test_recomputed_metrics_match_backtest_metrics():
    from dashboard.views.forecast_accuracy import FOLDS, recompute

    _need_files()
    bt = d.load_backtest()
    met = d.load_metrics()
    for fold in ("pooled_backtest", "2025-03"):
        got = recompute(bt, ["final_round", "snaive"], FOLDS[fold][1])
        for level in ("overall", "Product_Family", "h"):
            exp = met[(met["fold"] == fold) & (met["level"] == level) & met["model"].isin(["final_round", "snaive"])]
            merged = exp.astype({"group": str}).merge(got[got["level"] == level], on=["model", "group"])
            assert len(merged) == len(exp) > 0
            assert (merged["WAPE_x"] - merged["WAPE_y"]).abs().max() < 1e-6
            assert (merged["bias_x"] - merged["bias_y"]).abs().max() < 1e-6


@pytest.mark.dashboard
def test_download_page_renders():
    at = _app()
    at.switch_page(DOWNLOAD_PAGE).run()
    _ok(at)
    assert at.title[0].value == "Data download"
    assert len(at.get("download_button")) == 4
    assert _metric(at, "Forecast P10 / P50 / P90 with P50 revenue at 2026 prices") == "58,219 rows"


@pytest.mark.dashboard
def test_what_if_is_labeled_and_follows_the_coefficients():
    from dashboard import analysis as a

    at = _app()
    at.switch_page("views/what_if.py").run()
    _ok(at)
    assert any("Sensitivity estimate outside the model" in w.value for w in at.warning)
    assert at.selectbox(key="whatif_indicator").value == "ISM_Manufacturing_PMI"
    assert at.slider(key="whatif_shift").value == -3.0
    h, f = d.load_history(), d.load_forecast()
    sens = a.macro_sensitivity(a.family_yoy(h), d.load_macro(), d.load_macro_best_lag(), "ISM_Manufacturing_PMI",
                               a.covid_months(h))
    adj = a.apply_shift(f, sens[sens["Survives"]], -3.0)
    assert _metric(at, "Base P50 (19 months)") == "2,885,456"
    assert _metric(at, "Adjusted P50 (19 months)") == f"{adj['P50'].sum():,.0f}"
    assert adj["P50"].sum() < f["P50"].sum()
    coef = [df.value for df in at.dataframe if "Slope" in df.value.columns][0]
    assert {"Lag", "Slope", "R2", "N", "Factor", "Used"} <= set(coef.columns)
    assert len(coef) == f["Product_Family"].nunique()
    at.slider(key="whatif_shift").set_value(0.0).run()
    _ok(at)
    assert _metric(at, "Adjusted P50 (19 months)") == "2,885,456"


@pytest.mark.dashboard
def test_exports_and_exceptions_with_a_filter():
    from dashboard import analysis as a

    at = _app()
    at.switch_page("views/exceptions.py").run()
    _ok(at)
    ex = a.series_exceptions(d.load_forecast(), d.load_history(), d.load_series_profile(), d.load_sku_master(),
                             d.load_backtest(), d.load_anomalies())
    assert _metric(at, "Series to review") == f"{len(ex):,}"
    at.sidebar.multiselect(key="f_families").select("Hydraulic Systems").run()
    for page in ("views/procurement.py", "views/exceptions.py", DOWNLOAD_PAGE):
        at.switch_page(page).run()
        _ok(at)
        assert len(at.get("download_button")) >= 1
    hyd = d.load_forecast().query("Product_Family == 'Hydraulic Systems'")
    at.switch_page("views/procurement.py").run()
    assert _metric(at, "P50 (19 months)") == f"{hyd['P50'].sum():,.0f}"
    assert _metric(at, "P90 to buy (19 months)") == f"{hyd['P90'].sum():,.0f}"
    at.switch_page("views/exceptions.py").run()
    assert _metric(at, "Series to review") == f"{(ex['Product_Family'] == 'Hydraulic Systems').sum():,}"
    at.switch_page("views/lifecycle.py").run()
    _ok(at)
    assert any("No planned launch" in i.value for i in at.info)
