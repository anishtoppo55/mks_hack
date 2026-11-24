"""Check that two LightGBM fits with deterministic=True, force_col_wise=True give identical predictions."""
import numpy as np, pandas as pd, lightgbm as lgb

tr = pd.read_parquet("data/processed/features_train.parquet")
dic = pd.read_csv("reports/features/feature_dictionary.csv")
feats = [c for c, g in zip(dic["column"], dic["group"]) if g not in ("key", "target") and c != "year"] + ["h", "Region"]
B = pd.Timestamp("2023-03-01")
m = (tr["Date"] <= B) & (tr["w_train"] == 1) & tr["y"].notna()
s = (tr["Origin"] == B) & (tr["w_train"] == 1) & tr["y"].notna()
p = dict(objective="poisson", learning_rate=0.1, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
         bagging_freq=1, lambda_l2=1.0, max_bin=127, seed=0, num_threads=8, deterministic=True, force_col_wise=True, verbose=-1)
preds = []
for _ in range(2):
    b = lgb.train(p, lgb.Dataset(tr.loc[m, feats], tr.loc[m, "y"].to_numpy(float)), 60)
    preds.append(b.predict(tr.loc[s, feats]))
print("max abs diff", np.abs(preds[0] - preds[1]).max())
