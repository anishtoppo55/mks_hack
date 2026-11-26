"""Review v1 probes for 04_features outputs (run from workspace root with .venv/bin/python)."""
import numpy as np
import pandas as pd

D = "data/processed/"
tr = pd.read_parquet(D + "features_train.parquet")
ft = pd.read_parquet(D + "features_test.parquet")
pc = pd.read_parquet(D + "features_pc_uplift.parquet")
test = pd.read_csv("student_data/test.csv")
cm = pd.read_parquet(D + "clean_monthly.parquet")

print("== 1. customer in features_test vs test.csv per row")
diff = ft["Customer_Name"].astype(str).to_numpy() != test["Customer_Name"].to_numpy()
print("rows with different customer:", int(diff.sum()), "series:", test.loc[diff, ["SKU_ID", "Region"]].drop_duplicates().shape[0])
if diff.any():
    print(pd.DataFrame({"SKU": test.loc[diff, "SKU_ID"], "Region": test.loc[diff, "Region"], "Date": test.loc[diff, "Date"],
                        "test_csv": test.loc[diff, "Customer_Name"], "feat": ft.loc[diff, "Customer_Name"].astype(str)}).head(15))
cust_n = test.groupby(["SKU_ID", "Region"])["Customer_Name"].nunique()
print("test series with >1 customer inside the window:", int((cust_n > 1).sum()))
dch = ft["Sales_Channel"].astype(str).to_numpy() != test["Sales_Channel"].to_numpy()
print("rows with different channel:", int(dch.sum()))

print("== 2. constant-in-training flags")
for c in ["after_eol", "orion_na_shutdown", "price_announce_large", "nexon_strike", "red_sea_export", "pred_taper", "helios_india_line2"]:
    print(c, "train nonzero:", int((tr[c] != 0).sum()), "test nonzero:", int((ft[c] != 0).sum()))
print("price_change_pct values train:", sorted(tr["price_change_pct"].unique().tolist()), "test:", sorted(ft["price_change_pct"].unique().tolist()))
print("year train:", sorted(tr["year"].unique().tolist()), "test:", sorted(ft["year"].unique().tolist()))

print("== 3. PC uplift table coverage: which origins / columns differ")
ela = tr[tr["Product_Family"] == "Electrical Assemblies"]
m = ela.merge(pc, on=["Origin", "Date", "SKU_ID", "Region", "h"], suffixes=("", "_pc"))
cols = [c for c in pc.columns if c not in ["Origin", "Date", "SKU_ID", "Region", "h"]]
by_o = {}
for o, g in m.groupby("Origin"):
    by_o[o.strftime("%Y-%m")] = {c: round(float((~np.isclose(g[c].astype(float), g[c + "_pc"].astype(float), equal_nan=True)).mean() * 100), 1)
                                 for c in ["roll_mean_12", "Total_Demand", "series_age", "ewma_03", "frc_share", "months_since_last_order"]}
print(pd.DataFrame(by_o).T.tail(4))
print("pc origins:", sorted(pc["Origin"].dt.strftime("%Y-%m").unique()))
print("cols in pc table:", len(cols))
