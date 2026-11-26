"""Compare two tagged smoke runs in DEV_OUT: separate folders, both in the run log, and the EXTRA_PARAMS run changed the model.

Usage (workspace root): .venv/bin/python .agents/tasks/task-modeling-notebook/smoke_runs.py <base_tag> <extra_params_tag>
"""
import json
import os
import sys

import numpy as np
import pandas as pd

D = os.environ.get("DEV_OUT", "/tmp/mks3_smoke").rstrip("/") + "/"
A, B = sys.argv[1], sys.argv[2]
FILES = ["submission.csv", "forecast_quantiles.csv", "backtest_metrics.csv", "experiments.csv", "gbm_fits.csv",
         "backtest_predictions.parquet", "settings.json"]
st = {}
for t in (A, B):
    R = D + "outputs/runs/" + t + "/"
    assert sorted(os.listdir(R)) == sorted(FILES), (t, sorted(os.listdir(R)))
    st[t] = json.load(open(R + "settings.json"))
    assert st[t]["status"] == "finished" and st[t]["run_id"] == t
log = pd.read_csv(D + "outputs/runs/run_log.csv")
assert log["run_id"].is_unique and {A, B} <= set(log["run_id"]), log["run_id"].tolist()
assert st[A]["options"]["EXTRA_PARAMS"] == {} and st[B]["options"]["EXTRA_PARAMS"]
obj_a, obj_b = st[A]["chosen"]["lgb_params"]["objective"], st[B]["chosen"]["lgb_params"]["objective"]
assert obj_a != obj_b, (obj_a, obj_b)
sa = pd.read_csv(D + f"outputs/runs/{A}/submission.csv")["Units_Sold_Forecast"].to_numpy()
sb = pd.read_csv(D + f"outputs/runs/{B}/submission.csv")["Units_Sold_Forecast"].to_numpy()
pa = pd.read_parquet(D + f"outputs/runs/{A}/backtest_predictions.parquet")
pb = pd.read_parquet(D + f"outputs/runs/{B}/backtest_predictions.parquet")
assert not np.array_equal(sa, sb), "the EXTRA_PARAMS run gave the same submission"
assert not np.allclose(pa["f_gbm"], pb["f_gbm"]), "the EXTRA_PARAMS run gave the same backtest forecasts"
w = lambda d: float(np.abs(d["y"] - d["f_gbm"]).sum() / d["y"].sum())
row = lambda t: log[log["run_id"] == t].iloc[0]
print(f"RUNS OK: {A} ({obj_a}) and {B} ({obj_b}, EXTRA_PARAMS {st[B]['options']['EXTRA_PARAMS']}) kept separately | "
      f"rows of the submission that differ {int((sa != sb).sum()):,} of {len(sa):,}, totals {int(sa.sum()):,} vs {int(sb.sum()):,} | "
      f"f_gbm WAPE all folds {w(pa):.4f} vs {w(pb):.4f} | log WAPE_backtest {row(A)['WAPE_backtest']:.4f} vs {row(B)['WAPE_backtest']:.4f} | "
      f"runs in log {len(log)}")
