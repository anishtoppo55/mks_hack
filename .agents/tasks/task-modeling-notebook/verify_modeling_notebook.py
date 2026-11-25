"""Checks for notebooks/05_modeling.ipynb (run from workspace root).

Default (static) mode is for the notebook as delivered, not executed: structure, style and that every code cell compiles.
--executed is for after the notebook has been run: outputs, submission, quantile file and an independent metric recomputation
on the published default paths (which must equal the last published run folder), or with --run TAG on outputs/runs/TAG/.
"""
import filecmp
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
assert all(k in md_text[0] for k in ["outputs/submission.csv", "outputs/forecast_quantiles.csv", "How to run and iterate", "RUN_EXPERIMENTS",
                                     "outputs/runs/", "run_log.csv", "RUN_TAG", "PUBLISH", "ROUND_GRID", "EXTRA_PARAMS"])
for h in ["## 1. Setup and load", "## 2. Backtest harness", "## 3. Baselines", "## 4. ", "## 5. Global LightGBM", "## 6. Experiments",
          "## 7. ", "## 8. Save the backtest results", "## 9. Final fit at origin 2026-10", "## 10. Rule-based adjustments",
          "## 11. P10 / P50 / P90", "## 12. Hierarchy and integer forecasts", "## 13. Submission", "## 14. Final summary",
          "## 15. Run log and comparison"]:
    assert any(t.startswith(h) for t in md_text), f"heading missing: {h}"
n_dec = sum("**Decision:**" in t for t in md_text)
assert n_dec >= 12, f"only {n_dec} decision cells"
assert cells[-1]["cell_type"] == "markdown" and src(cells[-1]).startswith("## Summary for the pipeline step"), "final summary missing"
code_src = {i: src(c) for i, c in enumerate(cells) if c["cell_type"] == "code"}
opts = [s for s in code_src.values() if s.startswith("RUN_EXPERIMENTS = ")]
assert len(opts) == 1 and all(k in opts[0] for k in ["ORION_FACTOR", "COLD_BASE", "QUANTILE_LEVELS", "SUBMISSION_PATH", "EXTRA_PARAMS",
                                                     "ROUND_GRID = ", "ROUNDS_TOL = ", "RUN_TAG = ", "PUBLISH = ", "PUBLISH_TO"]), "run options cell"
all_code = "\n".join(code_src.values())
# r5_level: r3_tweedie settings with only the tag changed, the group-trend assert, and the bias drift cell after the breakdown
for k in ['RUN_TAG = "r5_level"', 'DEFAULT_OBJ, DEFAULT_ROUNDS = "tweedie", None', "ROUND_GRID = [300, 500, 800, 1200]",
          'EXTRA_PARAMS = {"learning_rate": 0.03, "tweedie_variance_power": 1.5}', "RUN_EXPERIMENTS = False ", "ROUNDS_TOL = 0.0 ",
          "PUBLISH = True "]:
    assert k in opts[0], f"run options: {k} missing"
GT = ["fr_level_12", "fr_trend_12_24", "fam_trend_12_24", "reg_trend_12_24", "fr_share_12", "fr_share_change"]
load_cell = [s for s in code_src.values() if 'fdict = pd.read_csv(FEAT + "feature_dictionary.csv")' in s]
assert len(load_cell) == 1 and all(c in load_cell[0] for c in GT) and "run 04_features first" in load_cell[0] \
    and "assert not miss" in load_cell[0], "group-trend column assert missing in the load cell"
code_order = [i for i in sorted(code_src)]
i_brk = next(i for i in code_order if code_src[i].startswith("LOSSES = {}"))
nxt = code_order[code_order.index(i_brk) + 1]
assert code_src[nxt].startswith("DRIFT = {}") and code_src[code_order[code_order.index(nxt) + 1]].startswith("plot_models = "), \
    "bias_drift cell must sit right after the breakdown cell and before the charts"
assert all(k in code_src[nxt] for k in ["sns.heatmap(", "contrib_family", "bias_region", "bias_h_bucket", "growth_family", "f_snaive"])
assert '"fam_trend_12_24", "fr_trend_12_24"]' in all_code, "BT_COLS lacks the group-trend columns"
assert '"reg_trend_12_24" not in PC_COLS' in all_code, "uplift assert must expect reg_trend_12_24 outside features_pc_uplift"
assert '"RUN_EXPERIMENTS", "features", "lgb_objective"' in all_code, "run comparison table must show the feature count"
# EXTRA_PARAMS must be merged after the objective settings, and the rounds grid must come from the run options
assert "**OBJECTIVES[obj], **EXTRA_PARAMS}" in all_code and "BASE_PARAMS.update(EXTRA_PARAMS)" not in all_code, "EXTRA_PARAMS merge order"
assert all_code.count("lgb.train(") == 2 and "lgb.train(gbm_params(obj)" in all_code and 'lgb.train(GBM_CONFIG["params"]' in all_code
assert '"params": gbm_params(OBJ)' in all_code and "MAX_ROUNDS" not in all_code and "CHECK_RUN = ROUND_GRID if RUN_EXPERIMENTS" in all_code
# every write goes to the run folder; only the publish step writes the default paths
for bad in ["to_csv(OUT", "to_parquet(DATA", "to_csv(OUTPUTS", 'OUTPUTS + "submission.csv")', "to_parquet(OUT"]:
    assert bad not in all_code, f"direct write to a default path: {bad}"
save_cells = [s for s in code_src.values() if "shutil.copyfile(RUN_DIR" in s]
assert len(save_cells) == 1 and "RUN_LOG" in save_cells[0] and '"settings.json"' in save_cells[0], "run log / publish cell"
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
# default: the published files at the default paths; --run TAG: the files in outputs/runs/TAG/
RUN = sys.argv[sys.argv.index("--run") + 1] if "--run" in sys.argv else None
if RUN:
    assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", RUN), "bad run tag"
    R = f"outputs/runs/{RUN}/"
    P = {n: R + n for n in ["submission.csv", "forecast_quantiles.csv", "backtest_metrics.csv", "backtest_predictions.parquet"]}
else:
    P = {"submission.csv": "outputs/submission.csv", "forecast_quantiles.csv": "outputs/forecast_quantiles.csv",
         "backtest_metrics.csv": "reports/modeling/backtest_metrics.csv",
         "backtest_predictions.parquet": "data/processed/backtest_predictions.parquet"}
assert n_png >= 4, f"only {n_png} image outputs"
run_log = pd.read_csv("outputs/runs/run_log.csv")
assert run_log["run_id"].is_unique and len(run_log) >= 1
if RUN:
    assert RUN in set(run_log["run_id"].astype(str)), f"{RUN} not in the run log"
else:
    pub = run_log[run_log["published"].astype(str) == "True"]
    assert len(pub), "no published run in the run log"
    R = f"outputs/runs/{pub['run_id'].iloc[-1]}/"
    for n, p in list(P.items()) + [("experiments.csv", "reports/modeling/experiments.csv"), ("gbm_fits.csv", "reports/modeling/gbm_fits.csv")]:
        assert filecmp.cmp(R + n, p, shallow=False), f"{p} is not the copy of the last published run {R}"
settings = json.load(open(R + "settings.json"))
assert settings["status"] == "finished" and all(k in settings for k in ["options", "chosen", "metrics"])
for k, v in settings["options"]["EXTRA_PARAMS"].items():
    assert settings["chosen"]["lgb_params"][k] == v, f"EXTRA_PARAMS {k} did not reach the model"
log_line = run_log[run_log["run_id"].astype(str) == str(settings["run_id"])]
assert len(log_line) == 1 and int(log_line["features"].iloc[0]) == len(settings["chosen"]["features"]), \
    "run log 'features' differs from the features in settings.json"
test = pd.read_csv("student_data/test.csv", usecols=["Date", "SKU_ID", "Region"])
sample = pd.read_csv("student_data/sample_submission.csv")
sub = pd.read_csv(P["submission.csv"])
assert list(sub.columns) == list(sample.columns) == ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]
assert len(sub) == 58219 and (sub[["Date", "SKU_ID", "Region"]].to_numpy() == test.to_numpy()).all(), "keys or order differ from test.csv"
assert sub.notna().all().all() and sub["Units_Sold_Forecast"].dtype.kind == "i" and (sub["Units_Sold_Forecast"] >= 0).all()
pat = re.compile(r"^\d{4}-\d{2}$")
assert sample["Date"].map(lambda d: bool(pat.match(d))).all() and sub["Date"].map(lambda d: bool(pat.match(d))).all()
q = pd.read_csv(P["forecast_quantiles.csv"])
assert len(q) == 58219 and (q[["Date", "SKU_ID", "Region"]].to_numpy() == test.to_numpy()).all()
assert ((q["P10"] <= q["P50"]) & (q["P50"] <= q["P90"]) & (q["P10"] >= 0)).all(), "quantiles not monotone"
assert (q["P50"] == sub["Units_Sold_Forecast"]).all(), "P50 differs from the submission"
ft = pd.read_parquet("data/processed/features_test.parquet", columns=["after_eol", "dormant"])
eol = ft["after_eol"].to_numpy() == 1
assert eol.sum() == 156 and (sub.loc[eol, "Units_Sold_Forecast"] == 0).all() and (q.loc[eol, ["P10", "P50", "P90"]] == 0).all().all()

# --- independent recomputation of backtest metrics --------------------------------
bp = pd.read_parquet(P["backtest_predictions.parquet"])
bm = pd.read_csv(P["backtest_metrics.csv"])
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
print("OK (executed):", f"run folder {R},", len(cells), "cells,", n_code, "code cells,", n_png, "charts,", n_dec, "decision cells |",
      f"submission {len(sub):,} rows in test.csv order, total {sub['Units_Sold_Forecast'].sum():,} units, 156 EOL rows at 0 |",
      f"quantiles monotone, P50 = submission | {n_chk + 1} metrics recomputed from backtest_predictions.parquet")
