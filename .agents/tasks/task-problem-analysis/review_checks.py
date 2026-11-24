"""Reviewer spot checks for problem.md (v1). Run from workspace root."""
import pandas as pd, numpy as np

src = open(".agents/tasks/task-problem-analysis/inspect_clean.py").read()
src = src.split('h("Family / BU')[0]
exec(src)

D = "student_data/"
print("\n##### REVIEW CHECKS")
# a) LatAm row counts around ERP migration
la = dd[dd["Reg"] == "Latin America"].groupby("Dp").size()
print("LatAm rows 2022-12..2023-08:", la.loc["2022-12-01":"2023-08-01"].to_dict())
la_u = dd[dd["Reg"] == "Latin America"].groupby("Dp")["U"].sum()
print("LatAm units 2022-12..2023-08:", la_u.loc["2022-12-01":"2023-08-01"].to_dict())

# b) null-region rows vs gaps
full = dd_nr.groupby(["SKU", "Reg"])["Dp"].agg(["min", "max"])
present = set(zip(dd_nr["Dp"], dd_nr["SKU"], dd_nr["Reg"]))
gaps = []
for (s, r), row in full.iterrows():
    for d in pd.date_range(row["min"], row["max"], freq="MS"):
        if (d, s, r) not in present:
            gaps.append((d, s, r))
gaps = pd.DataFrame(gaps, columns=["Dp", "SKU", "Reg"])
print("gap series-months:", len(gaps))
cand = nr[["Record_ID", "Dp", "SKU", "Cust"]].merge(gaps, on=["Dp", "SKU"], how="left")
# customer for the series
sc = dd_nr.groupby(["SKU", "Reg"])["Cust"].agg(lambda x: set(x))
cand["cust_ok"] = [ (c in sc.get((s, r), set())) if pd.notna(r) else False for c, s, r in zip(cand["Cust"], cand["SKU"], cand["Reg"])]
ok = cand[cand["cust_ok"]]
n_c = ok.groupby("Record_ID").size()
print("null-region rows:", len(nr), " with >=1 gap candidate (same SKU+month, customer matches):", n_c.index.nunique(),
      " exactly one candidate:", (n_c == 1).sum())
any_gap = cand.dropna(subset=["Reg"]).groupby("Record_ID").size()
print("null-region rows with any gap in same SKU+month (ignoring customer):", any_gap.index.nunique())
filled = ok[ok["Record_ID"].isin(n_c[n_c == 1].index)]
print("gaps that would be closed by unique matching:", filled[["Dp", "SKU", "Reg"]].drop_duplicates().shape[0])
# the 178 collisions: do they have a gap alternative?
fill2 = nr.join(sc_reg.rename("RegFill"), on=["SKU", "Cust"])
fill2["key_exists"] = [ (d, s, r) in present for d, s, r in zip(fill2["Dp"], fill2["SKU"], fill2["RegFill"])]
col = fill2[fill2["key_exists"]]
print("colliding null rows:", len(col), " of which have a unique gap candidate:", col["Record_ID"].isin(n_c[n_c == 1].index).sum())
# gaps by region in 2023-03..05
g = gaps[(gaps["Dp"] >= "2023-03-01") & (gaps["Dp"] <= "2023-05-01")]
print("gaps 2023-03..05 by region:", g.groupby("Reg").size().to_dict())
print("gaps by region overall:", gaps.groupby("Reg").size().to_dict())

# c) backorders whose next month is not in the stockout file
stk["Dp"] = pd.to_datetime(stk["Date"], format="%Y-%m")
keys = set(zip(stk["Dp"], stk["SKU_ID"], stk["Region"]))
bo = stk[stk["Backordered_Units"] > 0].copy()
bo["next_in"] = [ (d + pd.offsets.MonthBegin(1), s, r) in keys for d, s, r in zip(bo["Dp"], bo["SKU_ID"], bo["Region"])]
print("rows with Backordered>0:", len(bo), " next month in file:", bo["next_in"].sum(), " not in file:", (~bo["next_in"]).sum(),
      " backordered units not in file next month:", bo.loc[~bo["next_in"], "Backordered_Units"].sum())
# does train next month show spillover for those?
tr = dd_nr.set_index(["Dp", "SKU", "Reg"])["U"]
bo2 = bo[~bo["next_in"]]
nxt = [tr.get((d + pd.offsets.MonthBegin(1), s, r), np.nan) for d, s, r in zip(bo2["Dp"], bo2["SKU_ID"], bo2["Region"])]
med = dd_nr.groupby(["SKU", "Reg"])["U"].median()
mm = [med.get((s, r), np.nan) for s, r in zip(bo2["SKU_ID"], bo2["Region"])]
bo2 = bo2.assign(next_train=nxt, ser_med=mm)
bo2["excess"] = bo2["next_train"] - bo2["ser_med"]
print("for those: median(next train units - series median):", bo2["excess"].median(), " median backordered:", bo2["Backordered_Units"].median())

# d) EOL rows in test, predecessor/successor regions
test2 = pd.read_csv(D + "test.csv", dtype=str, keep_default_na=False)
test2["Dp"] = pd.to_datetime(test2["Date"], format="%Y-%m")
sk = sku.copy()
sk["E"] = pd.to_datetime(sk["EOL_Date"], format="%Y-%m")
tj = test2.merge(sk[["SKU_ID", "E"]], on="SKU_ID")
print("test rows after EOL:", (tj["Dp"] > tj["E"]).sum(), tj[tj["Dp"] > tj["E"]].groupby("SKU_ID").size().to_dict())
print("test rows per month:", test2.groupby("Date").size().to_dict())
for succ, pred in [("PMP-020", "PMP-003"), ("PTC-029", "PTC-005"), ("THM-012", "THM-001")]:
    a = test2[test2["SKU_ID"] == succ][["Region", "Customer_Name", "Sales_Channel"]].drop_duplicates()
    b = test2[test2["SKU_ID"] == pred][["Region", "Customer_Name", "Sales_Channel"]].drop_duplicates()
    print(succ, "regions:", a.values.tolist())
    print(pred, "regions:", b.values.tolist())
# historical pairs: does successor sell in same regions as predecessor?
for succ, pred in [("ELA-015", "ELA-014"), ("HYD-021", "HYD-020"), ("PMP-018", "PMP-017"), ("PTC-027", "PTC-025"), ("PTC-028", "PTC-026"), ("THM-010", "THM-009")]:
    ra = set(dd_nr[dd_nr["SKU"] == succ]["Reg"]); rb = set(dd_nr[dd_nr["SKU"] == pred]["Reg"])
    ua = dd_nr[dd_nr["SKU"] == succ].groupby("Dp")["U"].sum(); ub = dd_nr[dd_nr["SKU"] == pred].groupby("Dp")["U"].sum()
    print(f"  {pred}->{succ}: pred regions {sorted(rb)} succ regions {sorted(ra)} overlap {len(ra & rb)}; pred last12 mean {ub.iloc[-12:].mean():.0f}, succ first12 mean {ua.iloc[:12].mean():.0f}, succ first {ua.index.min().date()} pred last {ub.index.max().date()}")

# e) ELA months in shortage window not in stockout file: depressed?
ela = dd_nr[dd_nr["SKU"].str.startswith("ELA")].copy()
ela["in_stk"] = [ (d, s, r) in keys for d, s, r in zip(ela["Dp"], ela["SKU"], ela["Reg"])]
w = ela[(ela["Dp"] >= "2021-03-01") & (ela["Dp"] <= "2022-09-01")]
base = ela[(ela["Dp"] >= "2019-09-01") & (ela["Dp"] <= "2021-02-01")].groupby(["SKU", "Reg"])["U"].mean().rename("base")
w = w.join(base, on=["SKU", "Reg"])
w["ratio"] = w["U"] / w["base"]
print("ELA window rows in stockout file:", w["in_stk"].sum(), " not in file:", (~w["in_stk"]).sum())
print("median U/base, in file:", w.loc[w["in_stk"], "ratio"].median(), " not in file:", w.loc[~w["in_stk"], "ratio"].median())
post = ela[(ela["Dp"] >= "2022-10-01") & (ela["Dp"] <= "2023-09-01")].groupby(["SKU", "Reg"])["U"].mean().rename("post")
w = w.join(post, on=["SKU", "Reg"])
print("median U/post (2022-10..2023-09), in file:", (w.loc[w["in_stk"], "U"] / w.loc[w["in_stk"], "post"]).median(),
      " not in file:", (w.loc[~w["in_stk"], "U"] / w.loc[~w["in_stk"], "post"]).median())
# Non-ELA rows in stockout file outside window: how do they compare
# f) units missing recoverable
miss = dd[dd["U"].isna()]
print("null units rows (dedup):", len(miss), " with price>0 and revenue>0:", ((miss["P"] > 0) & (miss["R"] > 0)).sum())
# g) Helios India level shift
hel = dd_nr[(dd_nr["Cust"] == "Helios Auto Parts") & (dd_nr["Reg"] == "India")].groupby("Dp")["U"].sum()
print("Helios India units 2025-03..2026-10:", hel.loc["2025-03-01":"2026-10-01"].astype(int).tolist())
# h) Nexon Europe strike
nx = dd_nr[(dd_nr["Cust"] == "Nexon Motor Group") & (dd_nr["Reg"] == "Europe")].groupby("Dp")["U"].sum()
print("Nexon Europe 2023-07..2024-02:", nx.loc["2023-07-01":"2024-02-01"].astype(int).tolist())
# i) Export channel 2023-10..2024-06
ex = dd_nr[dd_nr["Ch"] == "Export"].groupby("Dp")["U"].sum()
print("Export 2023-10..2024-06:", ex.loc["2023-10-01":"2024-06-01"].astype(int).tolist())
# j) CRM upgrade 2025-02: any data effect (rows/null rates)
for m in ["2025-01-01", "2025-02-01", "2025-03-01"]:
    sub = train[train["Dp"] == m]
    print(m, "raw rows", len(sub), "null region", sub["Region"].isna().sum(), "null units", sub["U"].isna().sum(), "dup RID", sub["Record_ID"].duplicated().sum())
# k) Orion Driveline NA 2026 July/Aug pattern
ori = dd_nr[(dd_nr["Cust"] == "Orion Driveline") & (dd_nr["Reg"] == "North America")].groupby("Dp")["U"].sum()
print("Orion NA rows exist:", len(ori))
# l) customer switch: do switches coincide with level changes? count only
# m) negative units: does the series have a gap or zero that month? are they mirrored by a positive?
neg = dd_nr[dd_nr["U"] < 0]
print("negative rows:", len(neg))
