"""Checks for notebooks/05_modeling.ipynb (run from workspace root).

Default (static) mode is for the notebook as delivered, not executed: structure, style and that every code cell compiles.
--executed is for after the notebook has been run: outputs, submission, quantile file and an independent metric recomputation.
"""
import json
import re
import sys

import numpy as np
import pandas as pd

EXECUTED = "--executed" in sys.argv
NB = "notebooks/05_modeling.ipynb"
nb = json.load(open(NB))
cells = nb["cells"]
src = lambda c: "".join(c["source"])
DASHES = ("\u2014", "\u2013")

# --- structure and style (both modes) --------------------------------------------
assert nb["metadata"]["kernelspec"]["name"] == "python3"
n_code = n_png = 0
for i, c in enumerate(cells):
    s = src(c)
    assert not any(d in s for d in DASHES), f"cell {i} has an em or en dash"
    assert "Pending" not in s, f"cell {i} pending"
    if c["cell_type"] != "code":
        continue
    n_code += 1
    assert i > 0 and cells[i - 1]["cell_type"] == "markdown", f"cell {i} not preceded by markdown"
    prev = src(cells[i - 1])
    assert "**Purpose:**" in prev and "**Result:**" in prev, f"cell {i} markdown lacks Purpose/Result"
    assert s.strip(), f"cell {i} empty"
    code_only = "\n".join(l for l in s.splitlines() if not l.lstrip().startswith(("%", "!")))
    compile(code_only, f"cell {i}", "exec")
    if EXECUTED:
        assert c.get("execution_count") is not None, f"cell {i} not executed"
        for o in c.get("outputs", []):
            assert o["output_type"] != "error", f"cell {i} has error output"
            if "image/png" in o.get("data", {}):
                n_png += 1
            if o["output_type"] == "stream":
                assert not any(d in "".join(o["text"]) for d in DASHES), f"cell {i} prints a dash character"
    else:
        assert not c.get("outputs") and c.get("execution_count") is None, f"cell {i} has outputs: the notebook must not be executed"
md_text = [src(c) for c in cells if c["cell_type"] == "markdown"]
assert md_text[0].startswith("# 05 Modeling") and all(k in md_text[0] for k in ["**Goal:**", "**Inputs:**", "**Outputs:**", "**How to read"])
assert all(k in md_text[0] for k in ["outputs/submission.csv", "outputs/forecast_quantiles.csv", "How to run and iterate", "RUN_EXPERIMENTS"])
for h in ["## 1. Setup and load", "## 2. Backtest harness", "## 3. Baselines", "## 4. ", "## 5. Global LightGBM", "## 6. Experiments",
          "## 7. ", "## 8. Save the backtest results", "## 9. Final fit at origin 2026-10", "## 10. Rule-based adjustments",
          "## 11. P10 / P50 / P90", "## 12. Hierarchy and integer forecasts", "## 13. Submission", "## 14. Final summary"]:
    assert any(t.startswith(h) for t in md_text), f"heading missing: {h}"
n_dec = sum("**Decision:**" in t for t in md_text)
assert n_dec >= 12, f"only {n_dec} decision cells"
assert cells[-1]["cell_type"] == "markdown" and src(cells[-1]).startswith("## Summary for the pipeline step"), "final summary missing"
code_src = {i: src(c) for i, c in enumerate(cells) if c["cell_type"] == "code"}
opts = [s for s in code_src.values() if s.startswith("RUN_EXPERIMENTS = ")]
assert len(opts) == 1 and all(k in opts[0] for k in ["ORION_FACTOR", "COLD_BASE", "QUANTILE_LEVELS", "SUBMISSION_PATH"]), "run options cell"
sub_cell = [s for s in code_src.values() if "SUBMISSION_PATH, index=False" in s]
assert len(sub_cell) == 1 and all(k in sub_cell[0] for k in ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]), "submission cell"
if not EXECUTED:
    # the Result notes of the unexecuted sections must not quote results
    i9 = next(i for i, t in enumerate(cells) if src(t).startswith("## 9. Final fit"))
    for i in range(i9, len(cells) - 1):
        t = src(cells[i])
        if cells[i]["cell_type"] == "markdown" and "**Result:**" in t:
            assert t.split("**Result:**", 1)[1].strip().startswith("Not run yet."), f"cell {i} Result note is not 'Not run yet.'"
    print("OK (static):", len(cells), "cells,", n_code, "code cells,", n_dec, "decision cells, no outputs, all code cells compile")
    sys.exit(0)

# --- executed mode: outputs ------------------------------------------------------
assert n_png >= 4, f"only {n_png} image outputs"
test = pd.read_csv("student_data/test.csv", usecols=["Date", "SKU_ID", "Region"])
sample = pd.read_csv("student_data/sample_submission.csv")
sub = pd.read_csv("outputs/submission.csv")
assert list(sub.columns) == list(sample.columns) == ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]
assert len(sub) == 58219 and (sub[["Date", "SKU_ID", "Region"]].to_numpy() == test.to_numpy()).all(), "keys or order differ from test.csv"
assert sub.notna().all().all() and sub["Units_Sold_Forecast"].dtype.kind == "i" and (sub["Units_Sold_Forecast"] >= 0).all()
pat = re.compile(r"^\d{4}-\d{2}$")
assert sample["Date"].map(lambda d: bool(pat.match(d))).all() and sub["Date"].map(lambda d: bool(pat.match(d))).all()
q = pd.read_csv("outputs/forecast_quantiles.csv")
assert len(q) == 58219 and (q[["Date", "SKU_ID", "Region"]].to_numpy() == test.to_numpy()).all()
assert ((q["P10"] <= q["P50"]) & (q["P50"] <= q["P90"]) & (q["P10"] >= 0)).all(), "quantiles not monotone"
assert (q["P50"] == sub["Units_Sold_Forecast"]).all(), "P50 differs from the submission"
ft = pd.read_parquet("data/processed/features_test.parquet", columns=["after_eol", "dormant"])
eol = ft["after_eol"].to_numpy() == 1
assert eol.sum() == 156 and (sub.loc[eol, "Units_Sold_Forecast"] == 0).all() and (q.loc[eol, ["P10", "P50", "P90"]] == 0).all().all()

# --- independent recomputation of backtest metrics --------------------------------
bp = pd.read_parquet("data/processed/backtest_predictions.parquet")
bm = pd.read_csv("reports/modeling/backtest_metrics.csv")
BT = ["2023-03", "2023-09", "2024-03"]
n_chk = 0
for model in ["snaive", "final"]:
    for fold, d in [("pooled_backtest", bp[bp["fold"].isin(BT)]), ("pooled_all", bp)]:
        a, f = d["y"].astype(float), d["f_" + model].astype(float)
        w, b = np.abs(a - f).sum() / a.sum(), (f.sum() - a.sum()) / a.sum()
        r = bm[(bm["model"] == model) & (bm["fold"] == fold) & (bm["level"] == "overall")].iloc[0]
        assert abs(r["WAPE"] - w) < 1e-6 and abs(r["bias"] - b) < 1e-6, (model, fold, r["WAPE"], w)
        n_chk += 1
fam = "Electrical Assemblies"
d = bp[(bp["Product_Family"] == fam) & bp["fold"].isin(BT)]
w = np.abs(d["y"] - d["f_final"]).sum() / d["y"].sum()
r = bm[(bm["model"] == "final") & (bm["fold"] == "pooled_backtest") & (bm["level"] == "Product_Family") & (bm["group"] == fam)].iloc[0]
assert abs(r["WAPE"] - w) < 1e-6, (fam, r["WAPE"], w)
print("OK (executed):", len(cells), "cells,", n_code, "code cells,", n_png, "charts,", n_dec, "decision cells |",
      f"submission {len(sub):,} rows in test.csv order, total {sub['Units_Sold_Forecast'].sum():,} units, 156 EOL rows at 0 |",
      f"quantiles monotone, P50 = submission | {n_chk + 1} metrics recomputed from backtest_predictions.parquet")
