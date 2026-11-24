"""Review probes for 02_cleaning outputs (v1 review). Run from workspace root."""
import numpy as np
import pandas as pd

P = "data/processed/"
cm = pd.read_parquet(P + "clean_monthly.parquet")
reg = pd.read_csv(P + "anomaly_register.csv", dtype=str, keep_default_na=False)
stk = pd.read_parquet(P + "stockouts_clean.parquet")
test = pd.read_csv("student_data/test.csv", dtype=str, keep_default_na=False)
KEY = ["Date", "SKU_ID", "Region"]

print("== dtypes"); print(cm.dtypes.to_string())

print("\n== 1. revenue mismatch rows: old/new revenue ratio")
r18 = reg[(reg.Issue_ID == "18") & reg.Action.str.contains("did not reconcile")].copy()
r18["ratio"] = r18.Old_Value.astype(float) / r18.New_Value.astype(float)
print(r18["ratio"].describe())
print(pd.cut(r18["ratio"], [0, 0.05, 0.2, 0.5, 0.88, 0.99, 1.01, 1.12, 2, 5, 20, 1e9]).value_counts().sort_index().to_string())
odd = r18[(r18.ratio < 0.5) | (r18.ratio > 2)]
print(odd[["Record_ID", "Date", "SKU_ID", "Region", "Old_Value", "New_Value", "ratio"]].to_string())

# series median for the odd rows
med = cm[cm.Units_Sold > 0].groupby(["SKU_ID", "Region"]).Units_Sold.median().rename("series_median")
for _, r in odd.iterrows():
    row = cm[(cm.SKU_ID == r.SKU_ID) & (cm.Region == r.Region) & (cm.Date == r.Date + "-01")]
    print(r.Record_ID, r.SKU_ID, r.Region, r.Date, "units", row.Units_Sold.values, "median",
          med.get((r.SKU_ID, r.Region)))

print("\n== 1b. units vs series median for all 184 mismatch rows")
m = r18.merge(cm.assign(Date=cm.Date.dt.strftime("%Y-%m"))[KEY + ["Units_Sold"]], on=KEY)
m = m.join(med, on=["SKU_ID", "Region"])
m["u_vs_med"] = m.Units_Sold / m.series_median
print(m["u_vs_med"].describe())
print("rows with units > 5x median:", (m.u_vs_med > 5).sum())

print("\n== 2. collision key")
print(cm[(cm.SKU_ID == "PMP-007") & (cm.Region == "Europe") & cm.Date.between("2018-10-01", "2019-06-01")][
    KEY + ["Customer_Name", "Units_Sold", "Units_Demand", "n_source_rows", "Units_Status"]].to_string())
print("series median:", med.get(("PMP-007", "Europe")))

print("\n== 3. back-order adjusted rows")
ba = cm[cm.Backorder_Adjusted]
print("rows", len(ba), "demand<sold", (ba.Units_Demand < ba.Units_Sold).sum(),
      "demand==0", (ba.Units_Demand == 0).sum(), "sold==0", (ba.Units_Sold == 0).sum())
print("Backorder_Adjusted & Is_Stockout:", (cm.Backorder_Adjusted & cm.Is_Stockout).sum())
print("Backorder_Adjusted & Possible_Constraint:", (cm.Backorder_Adjusted & cm.Possible_Constraint).sum())
print("Backorder_Adjusted & Was_Negative:", (cm.Backorder_Adjusted & cm.Was_Negative).sum())
print("Backorder_Adjusted & Units_Rebuilt:", (cm.Backorder_Adjusted & cm.Units_Rebuilt).sum())
# floored rows: sold 0 means back-order did not ship?
fl = reg[(reg.Issue_ID == "26") & reg.Action.str.contains("floored")]
print("floored register rows:", len(fl))
print(fl[["Date", "SKU_ID", "Region", "Old_Value", "New_Value"]].head(20).to_string())

print("\n== 4. stockout rows: demand vs sold")
st = cm[cm.Is_Stockout].merge(stk[KEY + ["Requested_Units", "Carried_In_Units", "Shipped_Units", "Backordered_Units"]], on=KEY)
print("stockout rows", len(st), "demand<sold", (st.Units_Demand < st.Units_Sold).sum(),
      "requested<shipped", (st.Requested_Units < st.Shipped_Units).sum(),
      "sold != shipped", (st.Units_Sold != st.Shipped_Units).sum())
print("requested==0 & carried==0:", ((st.Requested_Units == 0) & (st.Carried_In_Units == 0)).sum(),
      "of which sold>0:", ((st.Requested_Units == 0) & (st.Carried_In_Units == 0) & (st.Units_Sold > 0)).sum())
print("Units_Status on stockout rows:", st.Units_Status.value_counts().to_dict())
# zero_order status but demand > 0?
print("zero_order cells with Units_Demand > 0:", ((cm.Units_Status == "zero_order") & (cm.Units_Demand > 0)).sum())
print("observed cells with Units_Demand == 0:", ((cm.Units_Status == "observed") & (cm.Units_Demand == 0)).sum())

print("\n== 5. Likely_Zero_Order")
lz = cm[cm.Likely_Zero_Order]
print("rows", len(lz), "status", lz.Units_Status.value_counts().to_dict())
# share of zero months in the same series
zero_share = cm.assign(z=cm.Units_Sold.eq(0)).groupby(["SKU_ID", "Region"]).z.mean()
print("zero share in series with Likely_Zero_Order:", zero_share.loc[lz.set_index(["SKU_ID", "Region"]).index.unique()].mean().round(3),
      "| all series:", zero_share.mean().round(3))
print("by region/date top:", lz.groupby([lz.Region, lz.Date.dt.year]).size().sort_values().tail(5).to_dict())

print("\n== 6. Possible_Constraint")
pc = cm[cm.Possible_Constraint]
print("rows", len(pc), "status", pc.Units_Status.value_counts().to_dict())

print("\n== 7. customer/channel last value vs test")
last = cm[cm.Source != "grid"].sort_values("Date").groupby(["SKU_ID", "Region"]).tail(1)[["SKU_ID", "Region", "Customer_Name", "Sales_Channel"]]
t = test.drop_duplicates(["SKU_ID", "Region"])[["SKU_ID", "Region", "Customer_Name", "Sales_Channel"]]
j = t.merge(last, on=["SKU_ID", "Region"], suffixes=("_test", "_clean"))
print("test series", len(t), "joined", len(j), "customer mismatch", (j.Customer_Name_test != j.Customer_Name_clean).sum(),
      "channel mismatch", (j.Sales_Channel_test != j.Sales_Channel_clean).sum())

print("\n== 8. grid missing_row with Units_Demand / Is_ flags; unknown_units demand")
print("unknown_units with demand notna:", (cm.Units_Status.eq("unknown_units") & cm.Units_Demand.notna()).sum())
print("Units_Demand NaN but Units_Sold notna:", (cm.Units_Demand.isna() & cm.Units_Sold.notna()).sum())
print("Units_Sold NaN but Units_Demand notna:", (cm.Units_Sold.isna() & cm.Units_Demand.notna()).sum())

print("\n== 9. unit x10 not-divisible row (ratio ~0.1)")
print(r18[(r18.ratio > 0.05) & (r18.ratio < 0.2)][["Record_ID", "Date", "SKU_ID", "Region", "Old_Value", "New_Value"]].to_string())

print("\n== 10. Was_Negative: units vs median")
wn = cm[cm.Was_Negative].join(med, on=["SKU_ID", "Region"])
print((wn.Units_Sold / wn.series_median).describe())

print("\n== 11. Back-order next months that are 2026-11 (forecast window)")
bo = stk[(stk.Backordered_Units > 0) & (stk.Date == "2026-10-01")]
print("2026-10 back-ordered rows:", len(bo), "units", bo.Backordered_Units.sum())

print("\n== 12. Units_Demand fraction non-integer")
print("non-integer demand:", (cm.Units_Demand.dropna() % 1 != 0).sum())
