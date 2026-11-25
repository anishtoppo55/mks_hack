"""Check the smoke-run outputs in DEV_OUT (default /tmp/mks3_smoke). Run from workspace root right after dev_run.py."""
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
print("SMOKE OK:", len(sub), "rows | total", int(sub["Units_Sold_Forecast"].sum()), "| P10/P50/P90 totals",
      int(q["P10"].sum()), int(q["P50"].sum()), int(q["P90"].sum()),
      "| EOL zeros", int((ft["after_eol"] == 1).sum()), "| dormant units", int(sub.loc[ft["dormant"].to_numpy() == 1, "Units_Sold_Forecast"].sum()),
      "| cold-start units", int(sub.loc[(ft["SB_Class_24"] == "no_history").to_numpy(), "Units_Sold_Forecast"].sum()))
