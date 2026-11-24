import pandas as pd, numpy as np
cm = pd.read_parquet("data/processed/clean_monthly.parquet")
it = pd.read_csv("reports/eda/intermittency_by_series.csv")
d = it[(it.Months_Since_Last_Order >= 6) & it.In_Test]
m = cm.merge(d[["SKU_ID","Region"]], on=["SKU_ID","Region"])
print("dormant test series last 12m status:", m[m.Date >= "2025-11-01"].Demand_Status.value_counts().to_dict())
i = it[it.SB_Class=="intermittent"]
print("ADI bands:", {b: int((i.ADI.round(1)==b).sum()) for b in [1.5,2.0,2.9,3.0]})
for sk in ["PMP-003","PTC-005","THM-001"]:
    s = cm[cm.SKU_ID==sk].groupby("Date")["Units_Demand"].sum()
    print(sk, "last12 mean", round(s["2025-11-01":].mean(),1), "prior12 mean", round(s["2024-11-01":"2025-10-01"].mean(),1), "2yrs before", round(s["2023-11-01":"2024-10-01"].mean(),1))
ml = pd.read_csv("reports/eda/macro_lag_correlations.csv")
print("N_2019_2022 range", ml.N_2019_2022.min(), ml.N_2019_2022.max(), "N_2023_2026", ml.N_2023_2026.min(), ml.N_2023_2026.max())
pt = pd.read_csv("reports/eda/powertrain_trend.csv"); print(pt.columns.tolist())
print("--- launch-pair unknown cells in months -3..+12 of successor launch")
sku = pd.read_parquet("data/processed/sku_master_clean.parquet")
for s,p in [("ELA-015","ELA-014"),("HYD-021","HYD-020"),("PMP-018","PMP-017"),("PTC-027","PTC-025"),("PTC-028","PTC-026"),("THM-010","THM-009")]:
    L = sku.loc[sku.SKU_ID==s,"Launch_Date"].iloc[0]
    w = cm[cm.SKU_ID.isin([s,p]) & cm.Date.between(L-pd.DateOffset(months=12), L+pd.DateOffset(months=11))]
    u = w[~w.Demand_Status.isin(["observed","zero_order"]) & ~w.Likely_Zero_Order]
    print(s, p, "unknown cells:", len(u), u.groupby("SKU_ID").size().to_dict())
print("ICE by family 2023-2025:")
pt = pd.read_csv("reports/eda/powertrain_trend.csv")
print(pt[(pt.Powertrain_Application=="ICE") & pt.Year.between(2022,2026)].pivot(index="Product_Family", columns="Year", values="Units"))
