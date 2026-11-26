"""Shared fixtures: a small synthetic world for the feature builder (no student_data needed)."""
import numpy as np
import pandas as pd
import pytest

REGIONS = ["Asia Pacific", "Europe", "India", "Latin America", "Middle East & Africa", "North America"]
MONTHS_HIST = pd.date_range("2019-01-01", "2026-10-01", freq="MS")
MONTHS_TEST = pd.date_range("2026-11-01", "2028-05-01", freq="MS")


def synthetic_inputs(seed=0):
    """Frames shaped like the cleaned and EDA tables that FeatureBuilder reads."""
    rng = np.random.default_rng(seed)
    sku = pd.DataFrame({
        "SKU_ID": ["ELA-001", "THM-002", "THM-003"],
        "Product_Family": ["Electrical Assemblies", "Thermal Systems", "Thermal Systems"],
        "Business_Unit": ["Power & Drive Systems", "Thermal", "Thermal"],
        "Size_Class": ["S", "M", "M"],
        "Powertrain_Application": ["EV", "ICE", "ICE"],
        "Launch_Date": pd.to_datetime(["2018-01-01", "2020-04-01", "2027-03-01"]),
        "EOL_Date": pd.to_datetime([None, "2027-12-01", None]),
        "Replaces_SKU": [None, None, "THM-002"],
    })
    series = [("ELA-001", r) for r in REGIONS] + [("THM-002", r) for r in ["Europe", "Middle East & Africa", "North America"]]
    customers = {"Asia Pacific": "Cust A", "Europe": "Cust B", "India": "Cust C", "Latin America": "Cust A",
                 "Middle East & Africa": "Cust B", "North America": "Cust A"}
    rows = []
    for s, r in series:
        start = pd.Timestamp("2019-01-01") if s == "ELA-001" else pd.Timestamp("2020-04-01")
        for d in MONTHS_HIST[MONTHS_HIST >= start]:
            cust = customers[r]
            if s == "ELA-001" and r == "Europe" and d >= pd.Timestamp("2023-01-01"):
                cust = "Cust C"  # one customer switch
            demand = float(rng.poisson(40 if r != "India" else 3))
            if rng.random() < 0.03:
                demand = np.nan
            rows.append({"Date": d, "SKU_ID": s, "Region": r, "Units_Demand": demand,
                         "Customer_Name": cust, "Sales_Channel": "Export" if r == "Europe" else "Direct OEM"})
    cm = pd.DataFrame(rows)
    fam = cm["SKU_ID"].map(sku.set_index("SKU_ID")["Product_Family"])
    cm["Product_Family"] = fam
    cm["Likely_Zero_Order"] = False
    cm.loc[cm.index[::97], "Likely_Zero_Order"] = True
    cm["Is_COVID"] = cm["Date"].between("2020-03-01", "2020-08-01")
    cm["Is_One_Off_Order"] = False
    cm["Possible_Constraint"] = (fam == "Electrical Assemblies") & cm["Date"].between("2021-03-01", "2022-09-01")

    sp = cm.groupby(["SKU_ID", "Region"])["Date"].min().rename("First_Date").reset_index()
    sp["Has_History"] = True
    sp = pd.concat([sp, pd.DataFrame({"SKU_ID": ["THM-003"], "Region": ["Europe"], "First_Date": [pd.NaT],
                                      "Has_History": [False]})], ignore_index=True)

    macro = pd.DataFrame({"Date": pd.date_range("2019-01-01", "2028-05-01", freq="MS")})
    macro["Year"], macro["Month"] = macro["Date"].dt.year, macro["Date"].dt.month
    n = len(macro)
    for col, base in [("ISM_Manufacturing_PMI", 50), ("New_Vehicle_Orders_Index", 100), ("Auto_Production_YoY_Pct", 2),
                      ("Industrial_Util_Rate_Pct", 78), ("EV_Adoption_Index", 20)]:
        macro[col] = base + np.cumsum(rng.normal(0, 1, n))

    ev = pd.DataFrame({
        "Event_ID": ["EV-024", "EV-038", "EV-039", "EV-052", "EV-062", "EV-090", "EV-091", "EV-092", "EV-093"],
        "Event_Type": ["Market Entry", "Strike", "Logistics", "Capacity", "Shutdown", "Holiday", "Holiday",
                       "Price Change", "Announcement"],
        "Description": ["MEA entry", "strike", "Red Sea", "second line", "shutdown", "Ramadan", "Lunar New Year",
                        "List prices up about 3.5% effective 1 January", "large increase announced"],
        "Start_Date": pd.to_datetime(["2022-01-01", "2023-10-01", "2024-01-01", "2025-09-01", "2027-07-01",
                                      "2024-03-01", "2025-01-01", "2024-01-01", "2022-11-01"]),
    })
    ev_month = pd.DataFrame([
        ("EV-024", "2022-01-01", 1.0, "Market Entry", "Region", "Middle East & Africa", None, "Middle East & Africa"),
        ("EV-038", "2023-10-01", 1.0, "Strike", "Customer", "Cust B | Europe", "Cust B", "Europe"),
        ("EV-039", "2024-01-01", 1.0, "Logistics", "Channel", "Export", None, None),
        ("EV-052", "2025-09-01", 1.0, "Capacity", "Customer", "Cust C | India", "Cust C", "India"),
        ("EV-062", "2027-07-01", 1.0, "Shutdown", "Customer", "Cust A | North America", "Cust A", "North America"),
        ("EV-090", "2024-03-01", 0.6, "Holiday", "Region", "Middle East & Africa", None, "Middle East & Africa"),
        ("EV-091", "2025-01-01", 0.3, "Holiday", "Region", "Asia Pacific", None, "Asia Pacific"),
    ], columns=["Event_ID", "Date", "Share_Of_Month_Active", "Event_Type", "Scope_Type", "Scope_Value",
                "Scope_Customer", "Scope_Region"])
    ev_month["Date"] = pd.to_datetime(ev_month["Date"])

    test_series = [(s, r) for s, r in series] + [("THM-003", "Europe")]
    test = pd.DataFrame([{"Date": d, "SKU_ID": s, "Region": r, "Customer_Name": customers[r] if s != "ELA-001" or r != "Europe" else "Cust C",
                          "Sales_Channel": "Export" if r == "Europe" else "Direct OEM"}
                         for s, r in test_series for d in MONTHS_TEST])
    best_lag = pd.DataFrame({"Product_Family": ["Thermal Systems"], "Indicator": ["ISM_Manufacturing_PMI"],
                             "Best_Lag_ExCOVID": [2], "Corr_ExCOVID": [0.5], "Survives": [True]})
    return {"cm": cm, "sp": sp, "sku": sku, "macro": macro, "ev": ev, "ev_month": ev_month, "test": test, "best_lag": best_lag}


@pytest.fixture
def synthetic():
    return synthetic_inputs()
