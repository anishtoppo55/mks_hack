"""Check the smoke-run outputs in DEV_OUT (default /tmp/mks3_smoke). Run from workspace root right after dev_run.py.

Checks the published (default-path) files and that they are byte-identical to the folder of the last run in the run log.
"""
import filecmp
import json
import os

import numpy as np
import pandas as pd

D = os.environ.get("DEV_OUT", "/tmp/mks3_smoke").rstrip("/") + "/"
test = pd.read_csv("student_data/test.csv", usecols=["Date", "SKU_ID", "Region"])
sub = pd.read_csv(D + "outputs/submission.csv")
q = pd.read_csv(D + "outputs/forecast_quantiles.csv")
ft = pd.read_parquet("data/processed/features_test.parquet", columns=["after_eol", "orion_na_shutdown", "dormant", "SB_Class_24"])
assert list(sub.columns) == ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"] and len(sub) == 58219
assert (sub[["Date", "SKU_ID", "Region"]].to_numpy() == test.to_numpy()).all()
assert sub["Units_Sold_Forecast"].dtype.kind == "i" and (sub["Units_Sold_Forecast"] >= 0).all() and sub.notna().all().all()
assert (sub.loc[ft["after_eol"].to_numpy() == 1, "Units_Sold_Forecast"] == 0).all()
assert (q[["Date", "SKU_ID", "Region"]].to_numpy() == test.to_numpy()).all() and (q["P50"] == sub["Units_Sold_Forecast"]).all()
assert ((q["P10"] <= q["P50"]) & (q["P50"] <= q["P90"]) & (q["P10"] >= 0)).all()
for f in ["backtest_metrics.csv", "experiments.csv", "gbm_fits.csv", "backtest_predictions.parquet"]:
    assert os.path.exists(D + f), f
log = pd.read_csv(D + "outputs/runs/run_log.csv")
assert log["run_id"].is_unique
last = log.iloc[-1]
R = D + "outputs/runs/" + str(last["run_id"]) + "/"
st = json.load(open(R + "settings.json"))
assert st["status"] == "finished" and st["run_id"] == last["run_id"] and st["published"]
pairs = [("submission.csv", D + "outputs/"), ("forecast_quantiles.csv", D + "outputs/"), ("backtest_metrics.csv", D),
         ("experiments.csv", D), ("gbm_fits.csv", D), ("backtest_predictions.parquet", D)]
for n, d in pairs:
    assert filecmp.cmp(R + n, d + n, shallow=False), f"published {n} differs from {R}"
fits = pd.read_csv(R + "gbm_fits.csv")
assert fits["fold"].iloc[-1] == "final 2026-10", "gbm_fits.csv in the run folder lacks the final fit"
abs_ = lambda m: int(sub.loc[m, "Units_Sold_Forecast"].sum())
nh, orion = (ft["SB_Class_24"] == "no_history").to_numpy(), ft["orion_na_shutdown"].to_numpy() == 1
print("SMOKE OK:", len(sub), "rows | run", last["run_id"], "| total", int(sub["Units_Sold_Forecast"].sum()), "| P10/P50/P90 totals",
      int(q["P10"].sum()), int(q["P50"].sum()), int(q["P90"].sum()),
      "| EOL zeros", int((ft["after_eol"] == 1).sum()), "| dormant units", abs_(ft["dormant"].to_numpy() == 1),
      "| cold-start P10/P50/P90", int(q.loc[nh, "P10"].sum()), abs_(nh), int(q.loc[nh, "P90"].sum()),
      "| Orion P10/P50/P90", int(q.loc[orion, "P10"].sum()), abs_(orion), int(q.loc[orion, "P90"].sum()),
      "| runs in log", len(log))
