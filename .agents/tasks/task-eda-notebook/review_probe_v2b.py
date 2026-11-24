import pandas as pd, numpy as np
# Does the historical predecessor ratio reflect lifecycle decline or market moves? Compare with the family total
# over the same calendar windows.
cm = pd.read_parquet("data/processed/clean_monthly.parquet")
sku = pd.read_parquet("data/processed/sku_master_clean.parquet")
cm = cm.merge(sku[["SKU_ID", "Product_Family"]], on="SKU_ID", how="left") if "Product_Family" not in cm else cm
fam = cm.groupby(["Product_Family", "Date"])["Units_Demand"].sum()
lc = pd.read_csv("reports/eda/launch_curves.csv")
pairs = {"ELA-014->ELA-015": "2023-03-01", "HYD-020->HYD-021": "2024-06-01", "PMP-017->PMP-018": "2022-01-01",
         "PTC-025->PTC-027": "2021-03-01", "PTC-026->PTC-028": "2023-12-01", "THM-009->THM-010": "2022-09-01"}
for a, b in [(-19, -8), (-16, -5), (-23, -12)]:
    out = []
    for p, L in pairs.items():
        L = pd.Timestamp(L)
        f = fam.loc[sku.loc[sku.SKU_ID == p.split("->")[0], "Product_Family"].iloc[0]]
        base = f[(f.index >= L - pd.DateOffset(months=12)) & (f.index < L)].mean()
        win = f[(f.index >= L + pd.DateOffset(months=a)) & (f.index <= L + pd.DateOffset(months=b))].mean()
        g = lc[(lc.pair == p) & lc.months_since_launch.between(a, b)]
        r = (g.predecessor_units / g.predecessor_level).mean()
        out.append({"pair": p, "pred_ratio": r, "family_ratio": win / base, "relative": r / (win / base),
                    "base_window": f"{(L - pd.DateOffset(months=12)).date()}..{(L - pd.DateOffset(months=1)).date()}"})
    o = pd.DataFrame(out)
    print(a, b); print(o.round(3).to_string()); print("means", o[["pred_ratio", "family_ratio", "relative"]].mean().round(3).to_dict())
