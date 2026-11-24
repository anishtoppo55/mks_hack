"""Scratch exploration of value-error classes (helper for writing the cleaning notebook)."""
import re
import numpy as np
import pandas as pd

D = "student_data/"
t = pd.read_csv(D + "train.csv", dtype=str, keep_default_na=False).replace(r"^\s*$", np.nan, regex=True)
MON = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
s = t["Date"].str.strip()
yf = s.str.extract(r"^(\d{4})[-/](\d{1,2})(?:-\d{1,2})?$")
mf = s.str.extract(r"^(\d{1,2})[-/](\d{4})$")
mn = s.str.extract(r"^([A-Za-z]{3})[ -](\d{4})$")
yr = yf[0].fillna(mf[1]).fillna(mn[1]).astype(int)
mo = yf[1].fillna(mf[0]).astype(float).fillna(mn[0].str.lower().map(MON)).astype(int)
yr = yr.where(yr != 2062, 2026)
t["D"] = pd.to_datetime(pd.DataFrame({"year": yr, "month": mo, "day": 1}))
t["LT"] = pd.to_datetime(t["Load_Timestamp"])
t = t.sort_values("LT", kind="stable").drop_duplicates("Record_ID", keep="last").sort_index()
sk = t["SKU_ID"].str.strip().str.upper().str.extract(r"^([A-Z]{3})[-_]?(\d{1,3})$")
t["S"] = sk[0] + "-" + sk[1].str.zfill(3)
REG = {"india": "India", "asia pacific": "Asia Pacific", "apac": "Asia Pacific", "asia-pacific": "Asia Pacific",
       "europe": "Europe", "eu": "Europe", "latin america": "Latin America", "latam": "Latin America",
       "latin-america": "Latin America", "north america": "North America", "n. america": "North America",
       "na": "North America", "middle east & africa": "Middle East & Africa", "middle east and africa": "Middle East & Africa",
       "me&a": "Middle East & Africa", "mea": "Middle East & Africa"}
t["R"] = t["Region"].str.strip().str.lower().map(REG)
u = pd.to_numeric(t["Units_Sold"].str.replace(",", "").str.strip().replace("-", np.nan), errors="coerce")
p = pd.to_numeric(t["Unit_Price_USD"])
r = pd.to_numeric(t["Revenue_USD"])
t["U"], t["P"], t["Rv"] = u, p, r
h2 = t["D"].between("2022-07-01", "2022-12-01")
base = t["P"].where((t["P"] > 0) & ~h2)
yrs = t["D"].dt.year
ref = base.groupby([t["S"], yrs]).transform("median")
alt = (t["P"].where(t["P"] > 0) / np.where(h2, 1.06, 1.0)).groupby([t["S"], yrs]).transform("median")
ref = ref.fillna(alt)
ref = ref * np.where(h2, 1.06, 1.0)
t["ref"] = ref
pr = t["P"] / ref
rr = t["Rv"] / (t["U"] * t["P"])
print("ref missing:", ref.isna().sum())
bins = [0, 0.5, 0.8, 0.9, 0.97, 1.03, 2, 5, 20, 50, 200, np.inf]
print(pd.cut(pr[t["P"] > 0], bins).value_counts().sort_index())
# Europe low: rr?
low = (pr > 0.8) & (pr < 0.9)
print("low rr:", pd.cut(rr[low], [0, 0.5, 0.95, 1.05, 2, np.inf]).value_counts().to_dict())
print("low by month", t.loc[low, "D"].value_counts().to_dict(), t.loc[low, "R"].value_counts(dropna=False).to_dict())
x10 = (pr > 5) & (pr < 20)
print("x10 rr:", pd.cut(rr[x10], [0, 0.5, 0.95, 1.05, 2, np.inf]).value_counts().to_dict(), "units null:", t.loc[x10, "U"].isna().sum())
x100 = (pr > 50) & (pr < 200)
print("x100 rr:", pd.cut(rr[x100], [0, 0.005, 0.02, 0.5, 0.95, 1.05, 2, np.inf]).value_counts().to_dict(), "units null", t.loc[x100, "U"].isna().sum())
# fix prices then look at rr
P2 = t["P"].copy(); R2 = t["Rv"].copy()
P2[x100] /= 100
P2[x10] /= 10; R2[x10] /= 10
P2[low] = ref[low]
rr2 = R2 / (t["U"] * P2)
lr = np.log10(rr2.where(rr2 > 0))
near = lr.round()
close = (lr - near).abs() < 0.05
print("rr2 buckets:", near.where(close, 99).value_counts(dropna=False).to_dict())
med = t["U"].where(t["U"] > 0).groupby([t["S"], t["R"]]).transform("median")
um = t["U"] / med
for k in [-2, -1, 1]:
    m = close & (near == k)
    print(k, "n", m.sum(), "units/median buckets:", pd.cut(um[m], [0, 0.03, 0.3, 3, 30, 300, np.inf]).value_counts().sort_index().to_dict())
    print("  units integer after /10:", ((t.loc[m, "U"] % 10) == 0).sum(), " /100:", ((t.loc[m, "U"] % 100) == 0).sum())
oth = ~close & lr.notna()
print("other rr rows", oth.sum())
print(t.loc[oth, ["D", "S", "R", "U", "P", "Rv"]].assign(P2=P2[oth], rr=rr2[oth], um=um[oth]).head(30))
# null units rebuild
nu = t["U"].isna()
reb = R2 / P2
ok = nu & (P2 > 0) & R2.notna()
print("null units:", nu.sum(), "rebuildable", ok.sum(), "near int:", (ok & ((reb - reb.round()).abs() < 0.01)).sum())
print("rebuilt values describe", reb[ok].describe())
print("rebuilt / median", pd.cut((reb / med)[ok], [-np.inf, 0, 0.03, 0.3, 3, 30, 300, np.inf]).value_counts().sort_index().to_dict())
# price 0 units>0
pz = (t["P"] == 0) & (t["U"] > 0)
print("price0 units>0", pz.sum(), "rev:", t.loc[pz, "Rv"].value_counts().head(3).to_dict())
# null units with price 0
print("null units price0", (nu & (t["P"] == 0)).sum(), " revenue there", t.loc[nu & (t["P"] == 0), "Rv"].value_counts(dropna=False).head().to_dict())
# zero units price
z = t["U"] == 0
print("zero units: price nonzero", (z & (t["P"] != 0)).sum(), " rev nonzero", (z & (t["Rv"] != 0)).sum())
# negatives
neg = t["U"] < 0
print("neg", neg.sum(), "rr2", pd.cut(rr2[neg], [0, 0.95, 1.05, np.inf]).value_counts().to_dict())
print("comma rows", t["Units_Sold"].str.contains(",", na=False).sum(), "their bucket", near[t["Units_Sold"].str.contains(",", na=False)].where(close, 99).value_counts().to_dict())
# THM-044
print(t[(t["S"] == "THM-044") & (t["R"] == "Latin America") & t["D"].between("2021-01-01", "2021-06-01")][["D", "U", "P", "Rv", "Customer_Name"]])
print("max um rows", t.assign(um=um).sort_values("um", ascending=False)[["D", "S", "R", "U", "P", "Rv", "um"]].head(12))

print("\n#### other rows")
raw = pd.read_csv(D + "train.csv", dtype=str, keep_default_na=False)
dupids = set(raw.loc[raw.duplicated("Record_ID", keep=False), "Record_ID"])
o = t[oth].assign(P2=P2[oth], R2=R2[oth], um=um[oth])
o["revp"] = o["R2"] / o["P2"]
print("in dup groups:", o["Record_ID"].isin(dupids).sum(), "of", len(o))
print("rev/price integer:", ((o["revp"] - o["revp"].round()).abs() < 0.01).sum())
print("rev/price / median:", pd.cut(o["revp"] / med[oth], [0, 0.3, 0.7, 1.5, 3, np.inf]).value_counts().sort_index().to_dict())
print("um:", pd.cut(o["um"], [0, 0.3, 0.7, 1.5, 3, np.inf]).value_counts().sort_index().to_dict())
# compare with the dropped duplicate row for same Record_ID
rawn = raw.copy()
rawn["U"] = pd.to_numeric(rawn["Units_Sold"].str.replace(",", "").str.strip().replace({"-": np.nan, "": np.nan}), errors="coerce")
rawn["Rv"] = pd.to_numeric(rawn["Revenue_USD"].replace("", np.nan))
rawn["P"] = pd.to_numeric(rawn["Unit_Price_USD"])
g = rawn[rawn["Record_ID"].isin(o["Record_ID"])]
print(g.sort_values(["Record_ID", "Load_Timestamp"])[["Record_ID", "Units_Sold", "Unit_Price_USD", "Revenue_USD", "Load_Timestamp"]].head(12))
# for dup groups that differ: is old row consistent?
dd = rawn[rawn["Record_ID"].isin(dupids)].copy()
dd["rr"] = dd["Rv"] / (dd["U"] * dd["P"])
dd["latest"] = dd.groupby("Record_ID")["Load_Timestamp"].transform("max") == dd["Load_Timestamp"]
diff = dd.groupby("Record_ID")["U"].transform("nunique") > 1
print("differing groups rr ok (latest):", ((dd["rr"] - 1).abs() < 0.01)[diff & dd["latest"]].mean(), "(older):", ((dd["rr"] - 1).abs() < 0.01)[diff & ~dd["latest"]].mean())
print("units latest/older ratio", (dd[diff & dd.latest].set_index("Record_ID")["U"] / dd[diff & ~dd.latest].set_index("Record_ID")["U"]).describe())

print("\n#### other rows excluding EUR")
o2 = o[~low[oth]]
print(len(o2))
print("rev/price integer:", ((o2["revp"] - o2["revp"].round()).abs() < 0.01).sum())
print("rr describe", (o2["R2"] / (o2["U"] * o2["P2"])).describe())
print("um", pd.cut(o2["um"], [0, 0.3, 0.7, 1.5, 3, np.inf]).value_counts().sort_index().to_dict())
print("revp/med", pd.cut(o2["revp"] / med[o2.index], [0, 0.3, 0.7, 1.5, 3, np.inf]).value_counts().sort_index().to_dict())
print("price/ref", (o2["P2"] / ref[o2.index]).describe())
print(o2[["D", "S", "R", "Units_Sold", "Unit_Price_USD", "Revenue_USD", "um"]].head(15).to_string())
print("units null rows: region", t.loc[nu, "R"].value_counts(dropna=False).to_dict())
la = t[(t["R"] == "Latin America") & t["D"].between("2023-03-01", "2023-05-01")]
print("LatAm EV-033 null units", la["U"].isna().sum(), "null rev", (la["U"].isna() & la["Rv"].isna()).sum(), "rebuildable", (la["U"].isna() & la["Rv"].notna() & (la["P"] > 0)).sum())
print("ERP SKUs", la.loc[la["U"].isna(), "S"].str[:3].value_counts().to_dict())
