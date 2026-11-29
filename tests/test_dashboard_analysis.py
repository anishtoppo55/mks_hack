"""Dashboard optional-view computations on synthetic frames: macro sensitivity, what-if shift, procurement, exceptions."""
import os

import numpy as np
import pandas as pd
import pytest

from dashboard import analysis as a
from dashboard import data as d

MONTHS = pd.date_range("2019-01-01", "2026-10-01", freq="MS")
FC_MONTHS = pd.date_range("2026-11-01", "2028-05-01", freq="MS")
COVID = pd.date_range("2020-03-01", "2020-08-01", freq="MS")
SLOPE, LAG = 0.02, 2


def _macro(seed=0):
    rng = np.random.default_rng(seed)
    months = pd.date_range("2019-01-01", "2028-05-01", freq="MS")
    return pd.DataFrame({"Date": months, "Year": months.year, "Month": months.month,
                         "ISM_Manufacturing_PMI": 50 + np.cumsum(rng.normal(0, 1.5, len(months)))})


def _history(macro, slope=SLOPE, lag=LAG):
    """Two series of one family whose log YoY demand is exactly slope x the 12-month PMI change at `lag`."""
    pmi = macro.set_index("Date")["ISM_Manufacturing_PMI"].shift(lag).reindex(MONTHS).bfill()
    rows = []
    for sku, scale in (("HYD-001", 100.0), ("HYD-002", 40.0)):
        u = scale * np.exp(slope * pmi.to_numpy())
        covid = MONTHS.isin(COVID)
        u = np.where(covid, u * 0.3, u)  # distorted COVID months, left out by the fit
        rows.append(pd.DataFrame({"Date": MONTHS, "SKU_ID": sku, "Region": "Europe",
                                  "Product_Family": "Hydraulic Systems", "Units_Demand": u, "Units_Sold": u,
                                  "Is_COVID": covid}))
    return pd.concat(rows, ignore_index=True)


def _best_lag(lag=LAG):
    return pd.DataFrame({"Product_Family": ["Hydraulic Systems"], "Indicator": ["ISM_Manufacturing_PMI"],
                         "Best_Lag_ExCOVID": [lag], "Best_Lag_Full": [lag], "Corr_ExCOVID": [0.9],
                         "Corr_Full": [0.8], "Survives": [True]})


def _forecast():
    rows = []
    for fam, sku in (("Hydraulic Systems", "HYD-001"), ("Thermal Management", "THM-001")):
        rows.append(pd.DataFrame({"Date": FC_MONTHS, "SKU_ID": sku, "Region": "Europe", "Product_Family": fam,
                                  "P10": 50.0, "P50": 100.0, "P90": 180.0}))
    return pd.concat(rows, ignore_index=True)


def test_fit_line_recovers_known_slope():
    rng = np.random.default_rng(1)
    x = pd.Series(rng.normal(0, 3, 200))
    y = 0.5 + 0.03 * x + rng.normal(0, 0.001, 200)
    fit = a.fit_line(y, x)
    assert fit["Slope"] == pytest.approx(0.03, abs=1e-3)
    assert fit["Intercept"] == pytest.approx(0.5, abs=1e-3)
    assert fit["R2"] > 0.99 and fit["N"] == 200
    assert np.isnan(a.fit_line(y.iloc[:2], x.iloc[:2])["Slope"])


def test_macro_sensitivity_recovers_slope_and_excludes_covid():
    macro = _macro()
    h = _history(macro)
    yoy = a.family_yoy(h)
    assert list(yoy.columns) == ["Hydraulic Systems"]
    cv = a.covid_months(h)
    assert list(cv) == list(COVID)
    s = a.macro_sensitivity(yoy, macro, _best_lag(), "ISM_Manufacturing_PMI", cv)
    r = s.iloc[0]
    assert r["Lag"] == LAG and bool(r["Survives"])
    assert r["Slope"] == pytest.approx(SLOPE, rel=1e-9)
    assert r["Intercept"] == pytest.approx(0.0, abs=1e-9)
    assert r["R2"] == pytest.approx(1.0)
    # 82 months with a year-ago base, minus 6 COVID months, the 6 months a year later and the first LAG months
    # whose lagged 12-month PMI change starts before 2019-01
    assert r["N"] == 82 - 12 - LAG
    # without the exclusion the distorted COVID months spoil the fit
    raw = a.macro_sensitivity(yoy, macro, _best_lag(), "ISM_Manufacturing_PMI").iloc[0]
    assert raw["R2"] < 0.99


def test_apply_shift_changes_p50_by_the_coefficient():
    sens = pd.DataFrame({"Product_Family": ["Hydraulic Systems"], "Lag": [LAG], "Slope": [SLOPE]})
    f = _forecast()
    shift = -3.0
    out = a.apply_shift(f, sens, shift)
    factor = np.exp(SLOPE * shift)
    hyd = out["Product_Family"] == "Hydraulic Systems"
    reached = hyd & (out["Date"] >= d.FORECAST_START + pd.DateOffset(months=LAG))
    assert (out.loc[reached, "Factor"] == factor).all()
    assert (out.loc[~reached, "Factor"] == 1.0).all()
    expected = f["P50"].sum() + (f.loc[reached, "P50"] * (factor - 1)).sum()
    assert out["P50"].sum() == pytest.approx(expected)
    assert out["P50"].sum() - f["P50"].sum() == pytest.approx(17 * 100 * (factor - 1))
    assert (out["Base_P50"] == f["P50"]).all()
    assert (out.loc[reached, "P90"] == 180.0 * factor).all()
    assert a.apply_shift(f, sens, 0.0)["P50"].sum() == f["P50"].sum()


def test_apply_shift_compounds_for_a_yoy_indicator():
    f = _forecast()
    shift = -3.0
    sens = pd.DataFrame({"Product_Family": ["Hydraulic Systems"], "Indicator": ["Auto_Production_YoY_Pct"],
                         "Lag": [LAG], "Slope": [SLOPE]})
    out = a.apply_shift(f, sens, shift)
    hyd = out["Product_Family"] == "Hydraulic Systems"
    months = (out["Date"].dt.year - 2026) * 12 + out["Date"].dt.month - 11
    one, two = np.exp(SLOPE * shift), np.exp(2 * SLOPE * shift)
    assert (out.loc[hyd & (months < LAG), "Factor"] == 1.0).all()
    assert np.allclose(out.loc[hyd & (months >= LAG) & (months < LAG + 12), "Factor"], one)
    assert np.allclose(out.loc[hyd & (months >= LAG + 12), "Factor"], two)
    assert (hyd & (months >= LAG + 12)).sum() == 19 - LAG - 12
    assert (out.loc[~hyd, "Factor"] == 1.0).all()
    # a level indicator moves the level once
    level = a.apply_shift(f, sens.assign(Indicator="ISM_Manufacturing_PMI"), shift)
    assert np.allclose(level.loc[hyd & (months >= LAG), "Factor"], one)


def test_procurement_plan_safety_stock():
    f = _forecast()
    m = a.procurement_plan(f, ("SKU_ID",), "MS")
    assert len(m) == 2 * 19
    assert (m["Safety_Stock"] == m["P90"] - m["P50"]).all()
    q = a.procurement_plan(f, ("SKU_ID", "Region"), "QS")
    assert set(q["Period"]) == {"2026Q4", "2027Q1", "2027Q2", "2027Q3", "2027Q4", "2028Q1", "2028Q2"}
    first = q[(q["SKU_ID"] == "HYD-001") & (q["Period"] == "2026Q4")].iloc[0]
    assert (first["P50"], first["P90"], first["Safety_Stock"]) == (200.0, 360.0, 160.0)
    assert q["P90"].sum() == f["P90"].sum() and q["Safety_Stock"].sum() == (f["P90"] - f["P50"]).sum()


def _exception_inputs():
    keys = [("A-1", "Europe"), ("B-1", "Europe"), ("C-1", "Europe"), ("D-1", "Europe"), ("E-1", "Europe"),
            ("F-1", "Europe"), ("G-1", "Europe"), ("H-1", "Europe")]
    fc = []
    for sku, reg in keys:
        p50 = {"A-1": 30.0, "B-1": 10.0}.get(sku, 10.0)
        p10, p90 = (2.0, 40.0) if sku == "B-1" else (8.0, 12.0)
        fc.append(pd.DataFrame({"Date": FC_MONTHS, "SKU_ID": sku, "Region": reg, "Product_Family": "Fam",
                                "P10": p10, "P50": p50, "P90": p90}))
    fc = pd.concat(fc, ignore_index=True)
    hist = []
    for sku, reg in keys:
        if sku == "D-1":
            continue  # cold start
        hist.append(pd.DataFrame({"Date": MONTHS[-12:], "SKU_ID": sku, "Region": reg, "Product_Family": "Fam",
                                  "Units_Demand": 10.0, "Units_Sold": 10.0}))
    hist = pd.concat(hist, ignore_index=True)
    sp = pd.DataFrame({"SKU_ID": [k[0] for k in keys], "Region": "Europe",
                       "Months_Since_Last_Order": [12 if k[0] == "E-1" else 0 for k in keys]})
    sm = pd.DataFrame({"SKU_ID": [k[0] for k in keys],
                       "EOL_Date": [pd.Timestamp("2027-06-01") if k[0] == "C-1" else pd.NaT for k in keys]})
    bt = pd.DataFrame({"fold": ["2025-03"] * 2 + ["2024-03"], "SKU_ID": ["F-1", "G-1", "G-1"],
                       "Region": "Europe", "y": [100.0, 100.0, 100.0], "f_final_round": [200.0, 110.0, 900.0]})
    an = pd.DataFrame({"SKU_ID": ["H-1"] * 60 + [None], "Region": ["Europe"] * 60 + [None]})
    return fc, hist, sp, sm, bt, an


def test_series_exceptions_reason_codes():
    ex = a.series_exceptions(*_exception_inputs())
    reasons = dict(zip(ex["SKU_ID"], ex["Reasons"]))
    assert reasons == {"A-1": "CHANGE", "B-1": "WIDE_BAND", "C-1": "EOL_IN_WINDOW", "D-1": "COLD_START",
                       "E-1": "DORMANT", "F-1": "HIGH_WAPE", "H-1": "MANY_ANOMALIES"}
    a1 = ex[ex["SKU_ID"] == "A-1"].iloc[0]
    assert a1["Hist_12m"] == 120.0 and a1["P50_12m"] == 360.0 and a1["Change"] == pytest.approx(2.0)
    b1 = ex[ex["SKU_ID"] == "B-1"].iloc[0]
    assert b1["Band"] == pytest.approx(38 / 10)
    f1 = ex[ex["SKU_ID"] == "F-1"].iloc[0]
    assert f1["Holdout_WAPE"] == pytest.approx(1.0)  # only the 2025-03 holdout fold counts
    assert (ex["N_Reasons"] == 1).all()
    # thresholds move the codes: a looser change rule clears A-1, a stricter WAPE rule flags G-1 (10% error)
    ex2 = a.series_exceptions(*_exception_inputs(), thresholds={"change": 3.0, "wape": 0.05})
    r2 = dict(zip(ex2["SKU_ID"], ex2["Reasons"]))
    assert "A-1" not in r2 and r2["G-1"] == "HIGH_WAPE"
    ex3 = a.series_exceptions(*_exception_inputs(), thresholds={"wape_min_actual": 1000})
    assert "F-1" not in set(ex3["SKU_ID"])


def test_csv_bytes_months():
    df = pd.DataFrame({"Date": pd.to_datetime(["2026-11-01"]), "P50": [3.0]})
    assert a.csv_bytes(df).decode() == "Date,P50\n2026-11,3.0\n"


def test_csv_bytes_lf_even_with_windows_linesep(monkeypatch):
    monkeypatch.setattr(os, "linesep", "\r\n")
    df = pd.DataFrame({"Date": pd.to_datetime(["2026-11-01"]), "P50": [3.0]})
    assert a.csv_bytes(df) == b"Date,P50\n2026-11,3.0\n"
