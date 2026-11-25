"""Numbers for the results.py text of the group_trend columns, read from the /tmp tables (argv[1])."""
import sys

import numpy as np
import pandas as pd

D = sys.argv[1].rstrip("/") + "/"
GT = ["fr_level_12", "fr_trend_12_24", "fam_trend_12_24", "reg_trend_12_24", "fr_share_12", "fr_share_change"]
tr = pd.read_parquet(D + "features_train.parquet")
ft = pd.read_parquet(D + "features_test.parquet")
pc = pd.read_parquet(D + "features_pc_uplift.parquet")
print("NaN % train:", (tr[GT].isna().mean() * 100).round(2).to_dict())
print("NaN % test:", (ft[GT].isna().mean() * 100).round(2).to_dict())
print("train describe:\n", tr[GT].describe().T.round(3).to_string())
ela = tr[tr["Product_Family"] == "Electrical Assemblies"]
base = pd.concat([ela, ft[ft["Product_Family"] == "Electrical Assemblies"]], ignore_index=True)
for c in GT:
    d = ~np.isclose(pc[c].to_numpy(float), base[c].to_numpy(float), equal_nan=True)
    by = pd.Series(d).groupby(pc["Origin"].dt.strftime("%Y-%m").to_numpy()).mean() * 100
    print(f"uplift differs {c}: all {d.mean() * 100:.1f}% | " + ", ".join(f"{k} {by[k]:.1f}" for k in ["2021-06", "2022-06", "2023-06", "2024-06", "2024-09", "2025-03", "2026-10"]))
