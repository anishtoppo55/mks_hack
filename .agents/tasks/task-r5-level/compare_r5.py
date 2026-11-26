"""Compare the /tmp 04 tables (argv[1]) with the user's real tables: every old column unchanged, only the six new ones added.

Run from workspace root: .venv/bin/python .agents/tasks/task-r5-level/compare_r5.py /tmp/r5
"""
import sys

import pandas as pd

NEW = sys.argv[1].rstrip("/") + "/"
GT_COLS = ["fr_level_12", "fr_trend_12_24", "fam_trend_12_24", "reg_trend_12_24", "fr_share_12", "fr_share_change"]
for name in ["features_train", "features_test", "features_pc_uplift"]:
    old = pd.read_parquet(f"data/processed/{name}.parquet")
    new = pd.read_parquet(f"{NEW}{name}.parquet")
    assert list(new.columns) == list(old.columns) + GT_COLS, (name, set(new.columns) ^ set(old.columns))
    assert len(new) == len(old), name
    bad = [c for c in old.columns if not new[c].equals(old[c])]
    assert not bad, (name, bad)
    print(f"{name}: {len(new):,} rows x {new.shape[1]} columns (old {old.shape[1]}); all {old.shape[1]} old columns equal")
old = pd.read_csv("reports/features/feature_dictionary.csv")
new = pd.read_csv(NEW + "feature_dictionary.csv")
assert new[new["group"] != "group_trend"].reset_index(drop=True).equals(old), "old dictionary rows changed"
assert list(new.loc[new["group"] == "group_trend", "column"]) == GT_COLS
for f in ["data/processed/cold_start_base.csv", "reports/features/origin_summary.csv"]:
    assert open(f, "rb").read() == open(NEW + f.split("/")[-1], "rb").read(), f
print(f"feature_dictionary: {len(new)} rows (old {len(old)}), old rows unchanged; cold_start_base and origin_summary identical")
print("COMPARE OK")
