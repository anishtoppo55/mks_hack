"""Structural and output checks for notebooks/03_eda.ipynb (run from workspace root)."""
import json
import os

import pandas as pd

NB = "notebooks/03_eda.ipynb"
OUT = "reports/eda/"
nb = json.load(open(NB))
cells = nb["cells"]
src = lambda c: "".join(c["source"])

# --- notebook structure -----------------------------------------------------
assert nb["metadata"]["kernelspec"]["name"] == "python3"
n_code = n_png = 0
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
            if "image/png" in o.get("data", {}):
                n_png += 1
    else:
        s = src(c)
        assert "\u2014" not in s and "\u2013" not in s, f"cell {i} has a dash character"
        assert "Pending" not in s, f"cell {i} pending"
assert n_png >= 7, f"only {n_png} image outputs"
md_text = [src(c) for c in cells if c["cell_type"] == "markdown"]
n_concl = sum("**Conclusion:**" in t and "**Decision for 04/05:**" in t for t in md_text)
assert n_concl >= 9, f"only {n_concl} conclusion cells"
last = src(cells[-1])
assert cells[-1]["cell_type"] == "markdown" and last.startswith("## 12. Summary") and "| Question |" in last, "summary missing"
n_outputs = sum(bool(c.get("outputs")) for c in cells if c["cell_type"] == "code")
assert n_outputs >= n_code * 0.8, "too few cells with stored outputs"

# --- outputs -----------------------------------------------------------------
SERIES = ["SKU_ID", "Region"]
required = ["seasonal_index_region.csv", "seasonal_index_family_region.csv", "intermittency_by_series.csv",
            "powertrain_trend.csv", "macro_lag_correlations.csv", "macro_best_lag.csv", "launch_curves.csv"]
for f in required:
    assert os.path.exists(OUT + f), f"missing {f}"

cm = pd.read_parquet("data/processed/clean_monthly.parquet")
test = pd.read_csv("student_data/test.csv")
hist = cm[SERIES].drop_duplicates()
test_series = test[SERIES].drop_duplicates()

it = pd.read_csv(OUT + "intermittency_by_series.csv")
cols = ["SKU_ID", "Region", "Product_Family", "n_months", "zero_share", "ADI", "CV2", "SB_Class", "Order_Cycle",
        "Months_Since_Last_Order", "Total_Demand", "In_Test"]
assert set(cols) <= set(it.columns), set(cols) - set(it.columns)
assert len(it) == len(hist) and not it.duplicated(SERIES).any(), "intermittency rows"
assert set(it["SB_Class"]) <= {"smooth", "erratic", "intermittent", "lumpy"}
assert it[cols].notna().all().all(), "NaN in intermittency table"

sp = pd.read_parquet("data/processed/series_profile.parquet")
assert not sp.duplicated(SERIES).any()
chk = test_series.merge(sp[SERIES + ["SB_Class"]], on=SERIES, how="left")
assert chk["SB_Class"].notna().all(), "test series missing from series_profile"
assert (chk["SB_Class"] == "no_history").sum() == 10

mlc = pd.read_csv(OUT + "macro_lag_correlations.csv")
assert len(mlc) == 7 * 8 * 7, len(mlc)
assert mlc["Product_Family"].nunique() == 7 and mlc["Indicator"].nunique() == 8 and set(mlc["Lag"]) == set(range(7))
assert not mlc.duplicated(["Product_Family", "Indicator", "Lag"]).any()
for c in ["Corr_Full", "Corr_ExCOVID", "Corr_2021H2_2022", "Corr_2023_2026", "N_Full", "N_ExCOVID"]:
    assert mlc[c].notna().all(), c
mbl = pd.read_csv(OUT + "macro_best_lag.csv")
assert len(mbl) == 56 and mbl[["Best_Lag_Full", "Best_Lag_ExCOVID", "Survives"]].notna().all().all()

sir = pd.read_csv(OUT + "seasonal_index_region.csv")
assert len(sir) == 72 and sir[["Region", "Month", "Index"]].notna().all().all()
assert (sir.groupby("Region")["Index"].mean().sub(1).abs() < 1e-9).all(), "region index not normalised"
sif = pd.read_csv(OUT + "seasonal_index_family_region.csv")
assert sif[["Product_Family", "Region", "Month", "Index"]].notna().all().all() and len(sif) == 7 * 6 * 12
pt = pd.read_csv(OUT + "powertrain_trend.csv")
assert set(pt["Powertrain_Application"]) == {"EV", "ICE", "Universal"} and "All" in set(pt["Product_Family"])
lc = pd.read_csv(OUT + "launch_curves.csv")
assert lc["pair"].nunique() == 6 and lc[["pair", "months_since_launch"]].notna().all().all()

print("OK:", len(cells), "cells,", n_code, "code cells,", n_png, "charts,", n_concl, "conclusions |",
      f"intermittency {len(it):,} rows | series_profile {len(sp):,} rows | macro {len(mlc)} rows")
