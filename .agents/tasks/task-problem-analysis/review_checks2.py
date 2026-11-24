"""Reviewer check 2: how does EV-033 (LatAm ERP migration) show up? Run from workspace root."""
import pandas as pd, numpy as np

src = open(".agents/tasks/task-problem-analysis/inspect_clean.py").read()
src = src.split('h("Family / BU')[0]
exec(src)
print("\n##### CHECK2")
x = dd_nr.copy()
med = x.groupby(["SKU", "Reg"])["U"].transform("median")
x["r"] = x["U"] / med
for reg in ["Latin America", "Europe"]:
    s = x[(x["Reg"] == reg) & (x["Dp"] >= "2022-11-01") & (x["Dp"] <= "2023-08-01")]
    g = s.groupby("Dp").agg(rows=("U", "size"), zero=("U", lambda v: (v == 0).sum()), null=("U", lambda v: v.isna().sum()),
                            med_ratio=("r", "median"), units=("U", "sum"))
    print(reg); print(g.to_string())
# LatAm 2023-02 spike: is it a few huge rows?
s = x[(x["Reg"] == "Latin America") & (x["Dp"] == "2023-02-01")].sort_values("U", ascending=False)
print(s[["SKU", "Cust", "U", "P", "R", "r"]].head(8).to_string())
la = x[(x["Reg"] == "Latin America") & (x["Dp"] >= "2023-03-01") & (x["Dp"] <= "2023-05-01") & (x["U"].isna())]
print("LatAm null-unit rows 2023-03..05:", len(la), " with revenue>0:", (la["R"] > 0).sum(), " revenue null:", la["R"].isna().sum(), " price>0:", (la["P"] > 0).sum())
allnull = dd[dd["U"].isna()]
print("all null-unit rows dedup:", len(allnull), " LatAm 2023-03..05 share:", len(la))
