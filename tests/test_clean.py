"""Cleaning rules on small synthetic frames (the ported functions in celeris_forecast.clean)."""
import numpy as np
import pandas as pd
import pytest

from celeris_forecast import clean

TS = "2023-08-01 10:00:00"


@pytest.fixture(autouse=True)
def empty_register():
    clean.register.clear()
    yield
    clean.register.clear()


def frame(**cols):
    n = len(next(iter(cols.values())))
    base = {"Record_ID": [f"R{i}" for i in range(n)], "SKU_ID": ["THM-001"] * n, "Region": ["Europe"] * n}
    base.update(cols)
    return pd.DataFrame(base)


# ---------------------------------------------------------------------------
# dates
def test_parse_dates_each_format():
    raw = ["2021/07", "Mar 2021", "2024-05-17", "2062-02", "2020-01", "11/2022", "Dec-2019"]
    df = frame(Date=raw, Year=["2021", "2021", "2024", "2026", "2020", "2022", "2019"],
               Month=["7", "3", "5", "2", "1", "11", "12"], Load_Timestamp=[TS] * len(raw))
    out = clean.parse_dates(df)
    expected = pd.to_datetime(["2021-07-01", "2021-03-01", "2024-05-01", "2026-02-01", "2020-01-01", "2022-11-01", "2019-12-01"])
    assert list(out["Date"]) == list(expected)
    assert (out["Date"].dt.day == 1).all()
    assert pd.api.types.is_datetime64_any_dtype(out["Load_Timestamp"])
    reg = clean.register_frame()
    assert set(reg.loc[reg["Issue_ID"] == 3, "Old_Value"]) == {"2062-02"}
    assert set(reg.loc[reg["Issue_ID"] == 2, "Old_Value"]) == {"2021/07", "Mar 2021", "2024-05-17", "11/2022", "Dec-2019"}


def test_year_2062_read_as_2026_and_year_month_rebuilt():
    df = frame(Date=["2062-03", "2024-01"], Year=["2062", "2024"], Month=["4", "1"], Load_Timestamp=[TS, TS])
    out = clean.parse_dates(df)
    assert out.loc[0, "Date"] == pd.Timestamp("2026-03-01")
    assert out["Year"].tolist() == [2026, 2024]
    assert out["Month"].tolist() == [3, 1]  # Month column one month ahead (issue #4) is rebuilt from Date
    reg = clean.register_frame()
    assert (reg["Issue_ID"] == 4).sum() == 2  # Year and Month of row 0


# ---------------------------------------------------------------------------
# duplicates
def test_dedup_drops_exact_copy_and_keeps_later_load():
    df = pd.DataFrame({
        "Record_ID": ["A", "A", "B", "B", "C"],
        "Date": pd.to_datetime(["2021-01-01"] * 5),
        "SKU_ID": ["THM-001"] * 5, "Region": ["Europe"] * 5,
        "Units_Sold": ["10", "10", "5", "8", "3"],
        "Load_Timestamp": pd.to_datetime(["2021-02-01", "2021-02-01", "2021-03-01", "2021-02-01", "2021-02-01"]),
    })
    out = clean.drop_duplicate_records(df)
    assert out["Record_ID"].tolist() == ["A", "B", "C"]
    assert out.loc[out["Record_ID"] == "B", "Units_Sold"].item() == "5"  # the later load (2021-03) wins
    actions = clean.register_counts("04 duplicates").set_index("Action")["Rows"].to_dict()
    assert actions == {"Dropped exact copy": 1, "Dropped older load (units and revenue differ, later load kept)": 1}


# ---------------------------------------------------------------------------
# labels
def test_canonical_sku_region_channel():
    assert clean.canon_sku(pd.Series(["bss-38", " HYD_006", "THM008", "PMP-004"])).tolist() == \
        ["BSS-038", "HYD-006", "THM-008", "PMP-004"]
    assert clean.canon_region(pd.Series(["APAC", "n. America", "NA ", "latam", "ME&A", "India "])).tolist() == \
        ["Asia Pacific", "North America", "North America", "Latin America", "Middle East & Africa", "India"]
    assert clean.canon_channel(pd.Series(["direct-oem", "T1 Distributor", "After-Market", "export"])).tolist() == \
        ["Direct OEM", "Tier-1 Distributor", "Aftermarket", "Export"]
    # an unknown value is left as it is so a check can catch it
    assert clean.canon_region(pd.Series(["Atlantis"])).tolist() == ["Atlantis"]


def test_customer_mapping_and_standardise_labels():
    mapping = clean.build_customer_mapping(["Solaris Automotive", "slaris automotive", "SOLARIS  AUTOMOTIVE Inc."],
                                           ["Solaris Automotive", "Nexon Motor Group"])
    assert set(mapping["Clean"]) == {"Solaris Automotive"}
    df = frame(SKU_ID=["thm_1", "THM-001"], Region=["eu", "Europe"], Sales_Channel=["oem direct", "Direct OEM"],
               Customer_Name=["slaris automotive", "Solaris Automotive"], Date=pd.to_datetime(["2021-01-01"] * 2))
    out = clean.standardise_labels(df, mapping)
    assert out["SKU_ID"].tolist() == ["THM-001", "THM-001"]
    assert out["Region"].tolist() == ["Europe", "Europe"]
    assert out["Sales_Channel"].tolist() == ["Direct OEM", "Direct OEM"]
    assert out["Customer_Name"].tolist() == ["Solaris Automotive", "Solaris Automotive"]
    assert len(clean.register_frame()) == 4  # only the changed values of row 0 are logged


# ---------------------------------------------------------------------------
# values
VALUE_ROWS = [
    # (case, units, price, revenue)
    ("ok", "5", "10", "50"),
    ("units x10", "50", "10", "50"),
    ("units x100", "500", "10", "50"),
    ("thousands separator", "1,200", "10", "1200"),
    ("price x100", "5", "1000", "50"),
    ("India x10", "5", "100", "500"),
    ("price 0", "5", "0", "0"),
    ("revenue x10", "5", "10", "500"),
    ("negative", "-5", "10", "-50"),
    ("rebuildable", "-", "10", "70"),
    ("ok2", "6", "10", "60"),
]


def run_value_fixes(rows):
    cases = [r[0] for r in rows]
    df = frame(Units_Sold=[r[1] for r in rows], Unit_Price_USD=[r[2] for r in rows], Revenue_USD=[r[3] for r in rows],
               Date=pd.to_datetime(["2021-05-01"] * len(rows)))
    parsed = clean.parse_numbers(df)
    reference, _ = clean.build_price_reference(parsed)
    priced = clean.add_list_price(parsed, reference)
    classified = priced.assign(Value_Class=clean.classify_values(priced))
    out = (classified.pipe(clean.fix_price_x100).pipe(clean.fix_india_x10).pipe(clean.fix_eur_price)
           .pipe(clean.fix_zero_price).pipe(clean.rebuild_missing_units).pipe(clean.fix_unit_scale)
           .pipe(clean.fix_revenue).pipe(clean.fix_negative_units))
    return out.set_index(pd.Index(cases, name="case")), reference


def test_price_reference_is_sku_year_median():
    _, reference = run_value_fixes(VALUE_ROWS)
    assert reference["Base_Price_USD"].tolist() == [10.0]


def test_value_classes():
    out, _ = run_value_fixes(VALUE_ROWS)
    vc = out["Value_Class"]
    assert vc["ok"] == "OK" and vc["ok2"] == "OK"
    assert vc["units x10"] == "units x10" and vc["thousands separator"] == "units x10"
    assert vc["units x100"] == "units x100"
    assert vc["price x100"] == "price x100"
    assert vc["India x10"] == "price and revenue x10 (India)"
    assert vc["price 0"] == "price 0 with units > 0"
    assert vc["revenue x10"] == "revenue x10"
    assert vc["rebuildable"] == "units missing, rebuildable"


def test_unit_scale_fixes():
    out, _ = run_value_fixes(VALUE_ROWS)
    u = out["Units_Sold"]
    assert u["units x10"] == 5 and u["units x100"] == 5
    assert u["thousands separator"] == 120  # '1,200' -> 1200, then x10 -> 120
    assert u["rebuildable"] == 7 and out.loc["rebuildable", "Units_Rebuilt"]
    assert u["negative"] == 5 and out.loc["negative", "Was_Negative"]
    assert out.loc["negative", "Revenue_USD"] == 50
    reg = clean.register_frame()
    assert (reg["Issue_ID"] == 13).sum() == 1  # thousands separator logged
    assert set(reg.loc[reg["Issue_ID"] == 14, "New_Value"]) == {"5.0"}


def test_price_and_revenue_fixes():
    out, _ = run_value_fixes(VALUE_ROWS)
    p, r = out["Unit_Price_USD"], out["Revenue_USD"]
    assert p["price x100"] == 10 and r["price x100"] == 50
    assert p["India x10"] == 10 and r["India x10"] == 50
    assert p["price 0"] == 10 and r["price 0"] == 50
    assert r["revenue x10"] == 50
    full = out[out["Units_Sold"] > 0]
    assert np.allclose(full["Revenue_USD"], full["Units_Sold"] * full["Unit_Price_USD"])


def test_dash_is_missing_not_zero():
    out, _ = run_value_fixes([("ok", "5", "10", "50"), ("dash", "-", "10", None), ("ok2", "6", "10", "60")])
    assert np.isnan(out.loc["dash", "Units_Sold"])
    assert out.loc["dash", "Units_Missing_Raw"]


# ---------------------------------------------------------------------------
# unconstrained demand from the stockout file
def demand_inputs():
    months = pd.to_datetime(["2021-01-01", "2021-02-01", "2021-03-01", "2021-04-01"])
    sales = pd.DataFrame({
        "Record_ID": ["R1", "R2", "R3", "R4"], "Date": months, "Year": months.year, "Month": months.month,
        "SKU_ID": "THM-001", "Region": "Europe", "Product_Family": "Thermal Systems", "Business_Unit": "Thermal",
        "SKU_Description": "Pump", "Customer_Name": "Cust A", "Sales_Channel": "Direct OEM",
        "Units_Sold": [10.0, np.nan, 8.0, 9.0], "Unit_Price_USD": [10.0, np.nan, 10.0, 10.0],
        "Revenue_USD": [100.0, np.nan, 80.0, 90.0], "List_Price_USD": 10.0, "Value_Class": "OK",
        "Is_ERP_Migration": False, "Likely_Zero_Order": [False, True, False, False],
    })
    stk = pd.DataFrame({
        "Date": pd.to_datetime(["2021-01-01", "2021-02-01", "2021-05-01"]), "SKU_ID": "THM-001", "Region": "Europe",
        "Requested_Units": [15, 12, 7], "Shipped_Units": [10, 6, 4], "Backordered_Units": [3, 2, 0],
    })
    reference = pd.DataFrame({"SKU_ID": ["THM-001"], "Year": [2021], "Base_Price_USD": [10.0]})
    master = pd.DataFrame({"SKU_ID": ["THM-001"], "Product_Family": ["Thermal Systems"], "Business_Unit": ["Thermal"],
                           "SKU_Description": ["Pump"]})
    return sales, stk, reference, master


def test_stockout_demand_rule():
    info = {}
    out = clean.apply_unconstrained_demand(*demand_inputs(), info=info).set_index("Date")
    # (2) stockout month: demand = requested units
    assert out.loc["2021-01-01", "Units_Demand"] == 15 and out.loc["2021-01-01", "Is_Stockout"]
    # (1) missing train units on a stockout month: shipped units, demand = requested
    assert out.loc["2021-02-01", "Units_Sold"] == 6 and out.loc["2021-02-01", "Units_Demand"] == 12
    assert out.loc["2021-02-01", "Units_From_Stockout"] and not out.loc["2021-02-01", "Likely_Zero_Order"]
    assert out.loc["2021-02-01", "Revenue_USD"] == 60
    # (4) back-order of 2021-02 ships in 2021-03, which is not in the stockout file: subtract it
    assert out.loc["2021-03-01", "Units_Demand"] == 6 and out.loc["2021-03-01", "Backorder_Adjusted"]
    # back-order of 2021-01 lands on 2021-02, which is in the file: no subtraction
    assert not out.loc["2021-02-01", "Backorder_Adjusted"]
    # plain month: demand = units sold
    assert out.loc["2021-04-01", "Units_Demand"] == 9
    # (3) stockout month without a sales row: new row, units = shipped, demand = requested
    new = out.loc["2021-05-01"]
    assert new["Source"] == "stockout_only" and new["Units_Sold"] == 4 and new["Units_Demand"] == 7
    assert new["Customer_Name"] == "Cust A" and new["Unit_Price_USD"] == 10
    assert info["demand_stats"]["stockout rows with no sales row (new rows)"] == 1


def test_backorder_floor_at_zero():
    sales, stk, reference, master = demand_inputs()
    stk.loc[1, "Backordered_Units"] = 50
    out = clean.apply_unconstrained_demand(sales, stk, reference, master).set_index("Date")
    assert out.loc["2021-03-01", "Units_Demand"] == 0


def test_aggregate_and_grid_keep_missing_as_missing():
    sales, stk, reference, master = demand_inputs()
    d = clean.apply_unconstrained_demand(sales, stk, reference, master)
    for col in clean.FLAG_COLS:
        if col not in d:
            d[col] = False
    keys = clean.aggregate_to_key(d)
    master = master.assign(EOL_Date=pd.to_datetime(["2021-08-01"]))
    grid = clean.build_monthly_grid(keys, master, reference).set_index("Date")
    assert grid.index.max() == pd.Timestamp("2021-08-01")  # stops at the EOL month
    assert grid.loc["2021-06-01", "Units_Status"] == "missing_row" and np.isnan(grid.loc["2021-06-01", "Units_Sold"])
    assert grid.loc["2021-06-01", "Customer_Name"] == "Cust A"
