"""Checks for the v1 review fixes of problem.md. Run from workspace root."""
import pandas as pd, numpy as np

src = open(".agents/tasks/task-problem-analysis/inspect_clean.py").read()
src = src.split('h("Family / BU')[0]
exec(src)
print("\n##### FIX CHECKS")

# Gap list per canonical SKU-Region series
full = dd_nr.groupby(["SKU", "Reg"])["Dp"].agg(["min", "max"])
present = set(zip(dd_nr["Dp"], dd_nr["SKU"], dd_nr["Reg"]))
gaps = []
for (s, r), row in full.iterrows():
    for d in pd.date_range(row["min"], row["max"], freq="MS"):
        if (d, s, r) not in present:
            gaps.append((d, s, r))
gaps = pd.DataFrame(gaps, columns=["Dp", "SKU", "Reg"])
sc = dd_nr.groupby(["SKU", "Reg"])["Cust"].agg(lambda x: set(x))
cand = nr[["Record_ID", "Dp", "SKU", "Cust"]].merge(gaps, on=["Dp", "SKU"], how="inner")
cand = cand[[c in sc.get((s, r), set()) for c, s, r in zip(cand["Cust"], cand["SKU"], cand["Reg"])]]
n_c = cand.groupby("Record_ID").size()
uniq = cand[cand["Record_ID"].isin(n_c[n_c == 1].index)]
print("null-region rows:", len(nr), " unique gap match:", len(uniq), " multi:", (n_c > 1).sum(), " none:", len(nr) - len(n_c))
closed = set(zip(uniq["Dp"], uniq["SKU"], uniq["Reg"]))
rem = gaps[[k not in closed for k in zip(gaps["Dp"], gaps["SKU"], gaps["Reg"])]]
print("gaps before:", len(gaps), " series with gaps before:", gaps.groupby(["SKU", "Reg"]).ngroups)
print("gaps after:", len(rem), " series with gaps after:", rem.groupby(["SKU", "Reg"]).ngroups)
print("remaining gaps by region:", rem.groupby("Reg").size().to_dict())

# Leftover null-region rows: what does SKU+Customer mode give, and does it collide?
left = nr[~nr["Record_ID"].isin(uniq["Record_ID"])]
lf = left.join(sc_reg.rename("RegFill"), on=["SKU", "Cust"])
print("leftover null-region rows:", len(left), " with SKU+Cust fill:", lf["RegFill"].notna().sum(),
      " fill key exists:", sum((d, s, r) in present for d, s, r in zip(lf["Dp"], lf["SKU"], lf["RegFill"])))

# LatAm null units during EV-033 vs other months
la = dd_nr[dd_nr["Reg"] == "Latin America"]
w = la[(la["Dp"] >= "2023-03-01") & (la["Dp"] <= "2023-05-01")]
o = la[(la["Dp"] < "2023-03-01") | (la["Dp"] > "2023-05-01")]
print("LatAm EV-033 null units:", w["U"].isna().sum(), " null rev among them:", w.loc[w["U"].isna(), "R"].isna().sum(),
      " price>0 among them:", (w.loc[w["U"].isna(), "P"] > 0).sum())
print("LatAm other months null units per month (mean):", round(o.groupby("Dp")["U"].apply(lambda v: v.isna().sum()).mean(), 1))
print("all dedup null units:", dd["U"].isna().sum())

# Back-order spillover not in file: does train have a next-month row?
stk["Dp"] = pd.to_datetime(stk["Date"], format="%Y-%m")
keys = set(zip(stk["Dp"], stk["SKU_ID"], stk["Region"]))
bo = stk[stk["Backordered_Units"] > 0].copy()
bo["nx"] = bo["Dp"] + pd.offsets.MonthBegin(1)
bo["next_in"] = [(d, s, r) in keys for d, s, r in zip(bo["nx"], bo["SKU_ID"], bo["Region"])]
b2 = bo[~bo["next_in"]]
tr = dd_nr.set_index(["Dp", "SKU", "Reg"])["U"]
nxt = pd.Series([tr.get((d, s, r), np.nan) for d, s, r in zip(b2["nx"], b2["SKU_ID"], b2["Region"])], index=b2.index)
print("not-in-file backorder rows:", len(b2), " next month has train row:", nxt.notna().sum(),
      " next month after 2026-10:", (b2["nx"] > "2026-10-01").sum(),
      " next train units < backordered:", (nxt < b2["Backordered_Units"]).sum())
