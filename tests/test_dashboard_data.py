"""Dashboard data layer: filters, timeline, forecast revenue and headline on synthetic frames, plus real-file checks."""
import json

import numpy as np
import pandas as pd
import pytest

from dashboard import data as d

HIST_MONTHS = pd.date_range("2025-01-01", "2026-10-01", freq="MS")
FC_MONTHS = pd.date_range("2026-11-01", "2028-05-01", freq="MS")
SERIES = [
    # SKU_ID, Region, Product_Family, Customer_Name, Sales_Channel
    ("ELA-001", "Europe", "Electrical Assemblies", "Cust A", "Export"),
    ("ELA-001", "India", "Electrical Assemblies", "Cust B", "Direct OEM"),
    ("THM-002", "Europe", "Thermal Systems", "Cust B", "Direct OEM"),
]


@pytest.fixture
def frames():
    """Small history, forecast and sku_master frames; THM-003 is a cold-start successor of THM-002."""
    hist = []
    for i, d_ in enumerate(HIST_MONTHS):
        for k, (sku, reg, fam, cust, ch) in enumerate(SERIES):
            price = 10.0 + k + (1.0 if d_.year == 2026 else 0.0)
            hist.append({"Date": d_, "SKU_ID": sku, "Region": reg, "Product_Family": fam, "Customer_Name": cust,
                         "Sales_Channel": ch, "Units_Sold": 10.0, "Units_Demand": 11.0, "Revenue_USD": 10.0 * price,
                         "List_Price_USD": price})
    history = pd.DataFrame(hist)
    fc = []
    fc_series = SERIES + [("THM-003", "Europe", "Thermal Systems", "Cust C", "Direct OEM")]
    for d_ in FC_MONTHS:
        for sku, reg, fam, cust, ch in fc_series:
            fc.append({"Date": d_, "SKU_ID": sku, "Region": reg, "Product_Family": fam, "Customer_Name": cust,
                       "Sales_Channel": ch, "P10": 5, "P50": 10, "P90": 20})
    forecast = pd.DataFrame(fc)
    sku_master = pd.DataFrame({"SKU_ID": ["ELA-001", "THM-002", "THM-003"], "Replaces_SKU": [None, None, "THM-002"]})
    return history, forecast, sku_master


# filters


@pytest.mark.parametrize("filters,expected", [
    (d.Filters(), 3),
    (d.Filters(families=("Thermal Systems",)), 1),
    (d.Filters(skus=("ELA-001",)), 2),
    (d.Filters(regions=("Europe",)), 2),
    (d.Filters(channels=("Direct OEM",)), 2),
    (d.Filters(customers=("Cust B",)), 2),
    (d.Filters(families=("Electrical Assemblies",), customers=("Cust B",)), 1),
    (d.Filters(skus=("NOPE",)), 0),
])
def test_apply_filters_each_dimension(frames, filters, expected):
    history, _, _ = frames
    out = d.apply_filters(history, filters)
    assert out.groupby(["SKU_ID", "Region"]).ngroups == expected
    assert len(out) == expected * len(HIST_MONTHS)


def test_apply_filters_empty_returns_all(frames):
    history, forecast, _ = frames
    assert d.apply_filters(history, d.Filters()) is history
    assert len(d.apply_filters(forecast, d.Filters())) == len(forecast)


def test_apply_filters_works_on_categories(frames):
    history, _, _ = frames
    cat = history.astype({c: "category" for c in ["SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel"]})
    out = d.apply_filters(cat, d.Filters(channels=("Export",)))
    assert set(zip(out["SKU_ID"], out["Region"])) == {("ELA-001", "Europe")}


def test_apply_filters_series_key_fallback(frames):
    history, forecast, _ = frames
    keys = d.series_keys(history, forecast)
    # a stockout-like frame with no Customer_Name, Sales_Channel or Product_Family
    stock = pd.DataFrame({"SKU_ID": ["ELA-001", "ELA-001", "THM-002", "THM-003", None],
                          "Region": ["Europe", "India", "Europe", "Europe", "Europe"], "Lost_Units": [1, 2, 3, 4, 5]})
    out = d.apply_filters(stock, d.Filters(channels=("Direct OEM",)), keys)
    assert out["Lost_Units"].tolist() == [2, 3, 4]
    out = d.apply_filters(stock, d.Filters(families=("Thermal Systems",)), keys)
    assert out["Lost_Units"].tolist() == [3, 4]
    # without keys a missing dimension is skipped
    assert len(d.apply_filters(stock, d.Filters(channels=("Direct OEM",)))) == len(stock)
    # rows with a missing Region match on SKU_ID only (anomaly register rows from the SKU master)
    anomalies = pd.DataFrame({"SKU_ID": ["THM-002", "ELA-001"], "Region": [np.nan, np.nan]})
    out = d.apply_filters(anomalies, d.Filters(families=("Thermal Systems",)), keys)
    assert out["SKU_ID"].tolist() == ["THM-002"]


def test_apply_filters_mixed_direct_and_keys(frames):
    history, forecast, _ = frames
    keys = d.series_keys(history, forecast)
    # backtest-like: has Product_Family and Customer_Name, lacks Sales_Channel
    bt = pd.DataFrame({"SKU_ID": ["ELA-001", "ELA-001", "THM-002"], "Region": ["Europe", "India", "Europe"],
                       "Product_Family": ["Electrical Assemblies", "Electrical Assemblies", "Thermal Systems"],
                       "Customer_Name": ["Cust A", "Cust B", "Cust B"]})
    out = d.apply_filters(bt, d.Filters(customers=("Cust B",), channels=("Direct OEM",), families=("Electrical Assemblies",)), keys)
    assert list(zip(out["SKU_ID"], out["Region"])) == [("ELA-001", "India")]


def test_filter_options_cascade(frames):
    history, forecast, _ = frames
    allopts = d.filter_options(history, forecast, d.Filters())
    assert allopts["families"] == ["Electrical Assemblies", "Thermal Systems"]
    assert allopts["skus"] == ["ELA-001", "THM-002", "THM-003"]
    opts = d.filter_options(history, forecast, d.Filters(families=("Thermal Systems",)))
    assert opts["families"] == allopts["families"]
    assert opts["skus"] == ["THM-002", "THM-003"]
    assert opts["regions"] == ["Europe"]
    assert opts["customers"] == ["Cust B", "Cust C"]
    opts = d.filter_options(history, forecast, d.Filters(skus=("ELA-001",), regions=("India",)))
    assert opts["channels"] == ["Direct OEM"]
    assert opts["customers"] == ["Cust B"]


# forecast revenue


def test_price_reference_is_last_price(frames):
    history, _, _ = frames
    prices = d.price_reference(history)
    assert prices.to_dict() == {"ELA-001": 12.0, "THM-002": 13.0}  # 2026 price; ELA-001 India (12) is last row


def test_forecast_revenue_fallbacks(frames):
    history, forecast, sku_master = frames
    prices = d.price_reference(history)
    out = d.forecast_revenue(forecast, prices, sku_master)
    cold = out[out["SKU_ID"] == "THM-003"]
    assert (cold["Price_Source"] == "predecessor").all()
    assert (cold["Price"] == 13.0).all()
    assert out.attrs["price_fallback_rows"] == len(FC_MONTHS)
    assert np.allclose(out["Revenue_P50"], out["P50"] * out["Price"])
    assert np.allclose(out["Revenue_P90"], out["P90"] * out["Price"])
    # without sku_master the cold-start SKU takes the family median
    out = d.forecast_revenue(forecast, prices)
    cold = out[out["SKU_ID"] == "THM-003"]
    assert (cold["Price_Source"] == "family_median").all()
    assert (cold["Price"] == 13.0).all()
    assert out["Price"].notna().all()


# timeline and headline


def test_timeline_split_continuity_and_sums(frames):
    history, forecast, sku_master = frames
    fr = d.forecast_revenue(forecast, d.price_reference(history), sku_master)
    tl = d.timeline(history, fr)
    assert list(tl.columns) == ["Date", "Part", "Units_Sold", "Units_Demand", "Revenue", "P10", "P50", "P90", "Revenue_P50",
                                "Months", "Partial", "Plot_Date"]
    assert (tl["Months"] == 1).all() and not tl["Partial"].any() and (tl["Plot_Date"] == tl["Date"]).all()
    assert tl["Date"].is_monotonic_increasing and not tl["Date"].duplicated().any()
    expected = pd.date_range(HIST_MONTHS[0], "2028-05-01", freq="MS")
    assert (tl["Date"].reset_index(drop=True) == pd.Series(expected)).all()
    hist, fc = tl[tl["Part"] == "History"], tl[tl["Part"] == "Forecast"]
    assert hist["Date"].max() == pd.Timestamp("2026-10-01")
    assert fc["Date"].min() == pd.Timestamp("2026-11-01")
    assert len(fc) == 19
    assert hist["Units_Sold"].sum() == history["Units_Sold"].sum()
    assert hist["Revenue"].sum() == pytest.approx(history["Revenue_USD"].sum())
    assert fc["P50"].sum() == forecast["P50"].sum()
    assert fc["Revenue_P50"].sum() == pytest.approx(fr["Revenue_P50"].sum())
    assert hist["P50"].isna().all() and fc["Units_Sold"].isna().all()


def test_timeline_filtered_fills_gaps_and_quarterly(frames):
    history, forecast, _ = frames
    history = history[~((history["SKU_ID"] == "THM-002") & (history["Date"] == "2025-06-01"))]
    tl = d.timeline(history, forecast, d.Filters(families=("Thermal Systems",)))
    hist = tl[tl["Part"] == "History"]
    assert len(hist) == len(HIST_MONTHS)
    assert hist.loc[hist["Date"] == "2025-06-01", "Units_Sold"].item() == 0
    assert tl.loc[tl["Part"] == "Forecast", "P50"].sum() == 2 * 10 * 19
    assert tl["Revenue_P50"].isna().all()  # no forecast_revenue applied
    q = d.timeline(history, forecast, freq="QS")
    assert q.loc[q["Part"] == "Forecast", "P50"].sum() == forecast["P50"].sum()
    assert q.loc[q["Part"] == "History", "Units_Sold"].sum() == history["Units_Sold"].sum()


@pytest.mark.parametrize("freq, expected", [
    # (Part, period start, months covered, partial) for every period, in order
    ("QS", [("History", f"{y}-{m:02d}-01", 3, False) for y, m in
            [(2025, 1), (2025, 4), (2025, 7), (2025, 10), (2026, 1), (2026, 4), (2026, 7)]]
     + [("History", "2026-10-01", 1, True), ("Forecast", "2026-10-01", 2, True)]
     + [("Forecast", f"{y}-{m:02d}-01", 3, False) for y, m in
        [(2027, 1), (2027, 4), (2027, 7), (2027, 10), (2028, 1)]]
     + [("Forecast", "2028-04-01", 2, True)]),
    ("YS", [("History", "2025-01-01", 12, False), ("History", "2026-01-01", 10, True),
            ("Forecast", "2026-01-01", 2, True), ("Forecast", "2027-01-01", 12, False),
            ("Forecast", "2028-01-01", 5, True)]),
])
def test_timeline_quarterly_yearly_partial_periods(frames, freq, expected):
    history, forecast, _ = frames
    tl = d.timeline(history, forecast, freq=freq)
    got = [(r.Part, f"{r.Date:%Y-%m-%d}", r.Months, bool(r.Partial)) for r in tl.itertuples()]
    assert got == expected
    # each period's total covers exactly its months: 4 forecast series x P50 10 per month
    fc = tl[tl["Part"] == "Forecast"]
    assert (fc["P50"] == fc["Months"] * 4 * 10).all()
    # points sit at the middle of the months they cover, on their own side of the boundary
    boundary = d.HISTORY_END + (d.FORECAST_START - d.HISTORY_END) / 2
    assert (fc["Plot_Date"] > boundary).all() and (fc["Plot_Date"] < d.FORECAST_END + pd.offsets.MonthEnd(0)).all()
    assert (tl.loc[tl["Part"] == "History", "Plot_Date"] <= boundary).all()
    first = fc.iloc[0]
    assert first["Plot_Date"] == pd.Timestamp("2026-12-01 12:00")  # middle of 2026-11-01..2027-01-01


def test_headline_totals(frames):
    history, forecast, _ = frames
    h = d.headline(forecast, history)
    assert h["months"] == 19
    assert (h["P10"], h["P50"], h["P90"]) == (5 * 4 * 19, 10 * 4 * 19, 20 * 4 * 19)
    assert h["history_demand"] == 11.0 * 3 * 19  # last 19 months: 2025-04..2026-10
    assert h["change"] == pytest.approx(h["P50"] / h["history_demand"] - 1)
    assert d.headline(forecast)["change"] is None


# data root and optional files


def test_data_root_env(monkeypatch, tmp_path):
    monkeypatch.delenv(d.ENV_ROOT, raising=False)
    assert d.data_root() == d.ROOT
    monkeypatch.setenv(d.ENV_ROOT, str(tmp_path))
    assert d.data_root() == tmp_path.resolve()
    assert d.path("submission") == tmp_path.resolve() / "outputs" / "submission.csv"


def test_loaders_use_root_and_tolerate_optional(monkeypatch, tmp_path):
    monkeypatch.setenv(d.ENV_ROOT, str(tmp_path))
    assert d.load_optional_json("data_quality") is None
    assert d.load_optional_csv("data_quality_checks") is None
    with pytest.raises(FileNotFoundError, match="CELERIS_DASHBOARD_ROOT"):
        d.load_run_log()
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs" / "pipeline_manifest.json").write_text(json.dumps({"stages": ["clean"]}), encoding="utf-8")
    assert d.load_optional_json("pipeline_manifest") == {"stages": ["clean"]}
    (tmp_path / "outputs" / "submission.csv").write_text("Date,SKU_ID,Region,Units_Sold_Forecast\n2026-11,A,Europe,7\n", encoding="utf-8")
    (tmp_path / "outputs" / "forecast_quantiles.csv").write_text(
        "Date,SKU_ID,Region,Product_Family,Customer_Name,Sales_Channel,P10,P50,P90\n2026-11,A,Europe,F,C,Export,3,8,12\n", encoding="utf-8")
    f = d.load_forecast()
    assert f["Date"].iloc[0] == pd.Timestamp("2026-11-01")
    assert f.attrs["submission_mismatch"] == 1


# real workspace files


def _need(*names):
    for name in names:
        p = d.path(name)
        if not p.exists():
            pytest.skip(f"{name} missing at {p}; run the pipeline or set {d.ENV_ROOT}")


@pytest.fixture(scope="module")
def real_forecast():
    _need("forecast_quantiles", "submission")
    return d.load_forecast()


@pytest.fixture(scope="module")
def real_history():
    _need("clean_monthly")
    return d.load_history()


@pytest.mark.dashboard
def test_real_forecast_matches_submission(real_forecast):
    sub = pd.read_csv(d.path("submission"))
    assert sub["Units_Sold_Forecast"].sum() == 2_885_456
    assert len(real_forecast) == 58_219
    assert real_forecast.attrs["submission_mismatch"] == 0
    assert real_forecast["Date"].min() == pd.Timestamp("2026-11-01")
    assert real_forecast["Date"].max() == pd.Timestamp("2028-05-01")
    h = d.headline(real_forecast)
    assert h["P50"] == 2_885_456 == sub["Units_Sold_Forecast"].sum()
    assert h["months"] == 19
    assert h["P10"] <= h["P50"] <= h["P90"]


@pytest.mark.dashboard
def test_real_history(real_history):
    assert real_history["Date"].min() == pd.Timestamp("2019-01-01")
    assert real_history["Date"].max() == pd.Timestamp("2026-10-01")
    assert len(real_history) == 245_537
    assert real_history.memory_usage(deep=True).sum() < 60e6


@pytest.mark.dashboard
def test_real_revenue_and_timeline(real_history, real_forecast):
    _need("sku_master_clean")
    fr = d.forecast_revenue(real_forecast, d.price_reference(real_history), d.load_sku_master())
    assert fr["Price"].notna().all()
    tl = d.timeline(real_history, fr)
    assert tl.loc[tl["Part"] == "Forecast", "P50"].sum() == 2_885_456
    assert tl.loc[tl["Part"] == "History", "Date"].between("2019-01-01", "2026-10-01").all()


LOADERS = [
    ("anomaly_register", d.load_anomalies), ("series_profile", d.load_series_profile),
    ("sku_master_clean", d.load_sku_master), ("stockouts_clean", d.load_stockouts), ("macro_clean", d.load_macro),
    ("events_monthly", d.load_events), ("backtest_predictions", d.load_backtest), ("backtest_metrics", d.load_metrics),
    ("cleaning_summary", d.load_cleaning_summary), ("issue_register", d.load_issue_register),
    ("dataset_overview", d.load_dataset_overview), ("experiments", d.load_experiments),
    ("macro_lag_correlations", d.load_macro_lags), ("macro_best_lag", d.load_macro_best_lag),
    ("seasonal_index_region", lambda: d.load_seasonal("region")),
    ("seasonal_index_family_region", lambda: d.load_seasonal("family_region")), ("run_log", d.load_run_log),
]


@pytest.mark.dashboard
@pytest.mark.parametrize("name,loader", LOADERS, ids=[n for n, _ in LOADERS])
def test_real_loaders(name, loader):
    _need(name)
    df = loader()
    assert len(df) > 0


@pytest.mark.dashboard
def test_real_settings_and_optional():
    _need("r5_settings")
    assert d.load_settings()["run_id"] == "r5_level"
    for name in ("data_quality", "pipeline_manifest"):
        out = d.load_optional_json(name)
        assert out is None or isinstance(out, (dict, list))
    out = d.load_optional_csv("data_quality_checks")
    assert out is None or isinstance(out, pd.DataFrame)


@pytest.mark.dashboard
def test_real_filters_on_side_frames(real_history, real_forecast):
    _need("stockouts_clean", "anomaly_register")
    keys = d.series_keys(real_history, real_forecast)
    fam = str(real_forecast["Product_Family"].iloc[0])
    f = d.Filters(families=(fam,))
    allowed = set(keys.loc[keys["Product_Family"] == fam, "SKU_ID"])
    for df in (d.load_stockouts(), d.load_anomalies()):
        out = d.apply_filters(df, f, keys)
        assert 0 < len(out) < len(df)
        assert set(out["SKU_ID"].astype(str)) <= allowed
