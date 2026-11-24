"""Structural and output checks for notebooks/02_cleaning.ipynb (run from workspace root)."""
import json

import pandas as pd

NB = "notebooks/02_cleaning.ipynb"
nb = json.load(open(NB))
cells = nb["cells"]
src = lambda c: "".join(c["source"])

# --- notebook structure -----------------------------------------------------
assert nb["metadata"]["kernelspec"]["name"] == "python3"
n_code = 0
for i, c in enumerate(cells):
    if c["cell_type"] == "code":
        n_code += 1
        assert i > 0 and cells[i - 1]["cell_type"] == "markdown", f"cell {i} not preceded by markdown"
        prev = src(cells[i - 1])
        assert "**Purpose:**" in prev and "**Result:**" in prev, f"cell {i} markdown lacks Purpose/Result"
        assert "Pending" not in prev, f"cell {i} result pending"
        assert src(c).strip(), f"cell {i} empty"
        assert c.get("execution_count") is not None, f"cell {i} not executed"
        for o in c.get("outputs", []):
            assert o["output_type"] != "error", f"cell {i} has error output"
            if o["output_type"] == "stream" and o["name"] == "stderr":
                print(f"warning: cell {i} stderr: {''.join(o['text'])[:200]}")
    else:
        assert "\u2014" not in src(c) and "\u2013" not in src(c), f"cell {i} has a dash character"
assert "Pending" not in src(cells[-1]), "summary pending"
n_outputs = sum(bool(c.get("outputs")) for c in cells if c["cell_type"] == "code")
assert n_outputs >= n_code * 0.6, "too few cells with stored outputs"

# --- outputs -----------------------------------------------------------------
sku = pd.read_csv("student_data/sku_master.csv", dtype=str)
test = pd.read_csv("student_data/test.csv", dtype=str)
cm = pd.read_parquet("data/processed/clean_monthly.parquet")
key = ["Date", "SKU_ID", "Region"]
assert not cm.duplicated(key).any(), "duplicate keys"
assert set(cm["Region"]) == set(test["Region"]), "regions"
assert set(cm["SKU_ID"]) <= set(sku["SKU_ID"]), "SKUs"
assert cm["Date"].min() == pd.Timestamp("2019-01-01") and cm["Date"].max() == pd.Timestamp("2026-10-01"), "date range"
for col in ["Units_Sold", "Units_Demand", "Units_Status", "Is_Stockout", "Was_Negative", "Is_Surcharge",
            "Is_ERP_Migration", "Is_COVID", "Possible_Constraint"]:
    assert col in cm.columns, col
assert (cm["Units_Demand"].dropna() >= 0).all(), "negative demand"
assert set(cm["Units_Status"]) == {"observed", "zero_order", "unknown_units", "missing_row"}
assert cm.loc[cm["Units_Status"].isin(["unknown_units", "missing_row"]), "Units_Sold"].isna().all(), "unknown units not NaN"
assert set(cm["Demand_Status"]) == {"observed", "zero_order", "unknown_units", "missing_row"}
assert cm.loc[cm["Demand_Status"].isin(["unknown_units", "missing_row"]), "Units_Demand"].isna().all(), "unknown demand not NaN"
assert (cm.loc[cm["Demand_Status"] == "zero_order", "Units_Demand"] == 0).all(), "zero_order demand"
assert not cm.duplicated(key).any() and (cm["n_source_rows"] <= 1).all(), "multi-row keys"

reg = pd.read_csv("data/processed/anomaly_register.csv")
required = ["File", "Record_ID", "Date", "SKU_ID", "Region", "Issue_ID", "Issue", "Category",
            "Column", "Old_Value", "New_Value", "Action", "Step"]
assert list(reg.columns) == required, reg.columns
assert len(reg) > 0
assert set(range(1, 36)) <= set(reg["Issue_ID"]), "issues missing from register"

macro = pd.read_parquet("data/processed/macro_clean.parquet")
assert len(macro) == 113 and not macro.isna().any().any(), "macro"
for f in ["sku_master_clean", "stockouts_clean", "events_clean", "events_monthly"]:
    assert len(pd.read_parquet(f"data/processed/{f}.parquet")) > 0, f
summary = pd.read_csv("reports/cleaning/cleaning_summary.csv")
assert len(summary) == 35

print("OK:", len(cells), "cells,", n_code, "code cells |", f"clean_monthly {len(cm):,} rows |",
      f"register {len(reg):,} rows")
