import time, resource
import numpy as np, pandas as pd, lightgbm as lgb

t0 = time.time()
tr = pd.read_parquet("data/processed/features_train.parquet")
dic = pd.read_csv("reports/features/feature_dictionary.csv")
feats = [c for c, g in zip(dic["column"], dic["group"]) if g not in ("key", "target") and c != "year"] + ["h"]
B = pd.Timestamp("2025-03-01")
m = (tr["Date"] <= B) & (tr["w_train"] == 1) & tr["y"].notna()
X = tr.loc[m, feats]; y = tr.loc[m, "y"].to_numpy()
s = (tr["Origin"] == B) & (tr["w_train"] == 1) & tr["y"].notna()
Xs = tr.loc[s, feats]; ys = tr.loc[s, "y"].to_numpy()
print("train rows", len(X), "score rows", len(Xs))
for name, extra, R in [
    ("tw lr.1 bin63 colwise", dict(objective="tweedie", tweedie_variance_power=1.3, learning_rate=0.1, max_bin=63, force_col_wise=True), 400),
    ("tw lr.1 bin255 rowwise", dict(objective="tweedie", tweedie_variance_power=1.3, learning_rate=0.1, force_row_wise=True), 400),
    ("l2log lr.1 bin63", dict(objective="regression", learning_rate=0.1, max_bin=63, force_col_wise=True), 400),
]:
    t = time.time()
    yy = np.log1p(y) if name.startswith("l2log") else y
    ds = lgb.Dataset(X, yy, params={"max_bin": extra.get("max_bin", 255)})
    p = dict(num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, seed=0,
             num_threads=8, verbose=-1, **extra)
    b = lgb.train(p, ds, R)
    print(name, "fit", round(time.time() - t, 1))
    for k in [100, 200, 300, 400]:
        f = b.predict(Xs, num_iteration=k)
        if name.startswith("l2log"):
            f = np.expm1(f)
        print(k, round(np.abs(ys - f).sum() / ys.sum(), 4), round((f.sum() - ys.sum()) / ys.sum(), 4))
print("maxrss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
