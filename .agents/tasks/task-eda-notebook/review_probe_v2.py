import pandas as pd, numpy as np
lc = pd.read_csv("reports/eda/launch_curves.csv")
sku = pd.read_parquet("data/processed/sku_master_clean.parquet")
print(sku[sku["Replaces_SKU"].notna()][["SKU_ID", "Replaces_SKU", "Launch_Date"]])
lc["r"] = lc["predecessor_units"] / lc["predecessor_level"]
for a, b in [(-19, -8), (-16, -5), (-23, -12)]:
    w = lc[lc["months_since_launch"].between(a, b)]
    g = w.groupby("pair")["r"].agg(["mean", "count"])
    print(a, b); print(g.round(3)); print("mean of pairs", g["mean"].mean().round(3), "median", g["mean"].median().round(3))

# total demand index around the same calendar windows (market drift)
cm = pd.read_parquet("data/processed/clean_monthly.parquet")
tot = cm.groupby("Date")["Units_Demand"].sum()
print(tot.resample("YE").sum())

pt = pd.read_csv("reports/eda/powertrain_trend.csv")
print(pt[pt.Product_Family == "All"].round(1).to_string())
print(pt.isna().sum())
mb = pd.read_csv("reports/eda/macro_best_lag.csv")
print(mb.columns.tolist())
print(mb["Survives"].sum(), mb[mb.Survives & (mb.Best_Lag_ExCOVID >= 1)].sort_values("Corr_ExCOVID", key=abs, ascending=False).groupby("Product_Family").head(1)[["Product_Family", "Indicator", "Best_Lag_ExCOVID", "Corr_ExCOVID"]])
print(mb[mb.Survives & (mb.Corr_Full_Same_Lag.abs() < 0.229)][["Product_Family", "Indicator", "Best_Lag_ExCOVID", "Corr_ExCOVID", "Corr_Full_Same_Lag", "Best_Lag_Full", "Corr_Full"]])
xc = pd.read_csv("reports/eda/macro_lag_correlations.csv")
print(xc.columns.tolist(), len(xc))
sp = pd.read_parquet("data/processed/series_profile.parquet")
print(sp.shape, sp.columns.tolist())
