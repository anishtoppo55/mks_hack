"""Second profiling pass: canonicalise labels and re-measure series-level facts.
Run from workspace root:
python3 .agents/tasks/task-problem-analysis/inspect_clean.py > .agents/tasks/task-problem-analysis/inspect_clean_output.txt
"""
import difflib
import re
import numpy as np
import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_rows", 200)
D = "student_data/"


def h(t):
    print("\n" + "=" * 100 + "\n" + t + "\n" + "=" * 100)


train = pd.read_csv(D + "train.csv", dtype=str, keep_default_na=False, na_values=[""])
test = pd.read_csv(D + "test.csv", dtype=str)
sku = pd.read_csv(D + "sku_master.csv", dtype=str, keep_default_na=False, na_values=[""])
stk = pd.read_csv(D + "inventory_stockouts.csv")
mac = pd.read_csv(D + "macro_indicators.csv", dtype=str, keep_default_na=False, na_values=[""])

MON = {m: i for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}


def parse_date(s):
    s = s.strip()
    m = re.fullmatch(r"(\d{4})[-/](\d{1,2})(?:-\d{1,2})?", s)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
    else:
        m = re.fullmatch(r"(\d{1,2})[-/](\d{4})", s)
        if m:
            y, mo = int(m.group(2)), int(m.group(1))
        else:
            m = re.fullmatch(r"([A-Za-z]{3})[ -](\d{4})", s)
            y, mo = int(m.group(2)), MON[m.group(1).title()]
    return pd.Timestamp(year=y, month=mo, day=1)


train["Dp"] = train["Date"].map(parse_date)
yr_bad = train["Dp"].dt.year > 2026
print("rows with Date year > 2026 (raw):", yr_bad.sum(), " their Year column values:", train.loc[yr_bad, "Year"].value_counts().to_dict())
# 2062 is a transposed 2026; Year column and Load_Timestamp agree on 2026
train.loc[yr_bad, "Dp"] = train.loc[yr_bad, "Dp"].map(lambda d: d.replace(year=2026))
print("Date range after fix:", train["Dp"].min().date(), train["Dp"].max().date(), " months:", train["Dp"].nunique())
lt = pd.to_datetime(train["Load_Timestamp"])
lag = (lt.dt.year - train["Dp"].dt.year) * 12 + lt.dt.month - train["Dp"].dt.month
print("load lag in months (load month minus Date month) value counts:", lag.value_counts().sort_index().to_dict())


def canon_sku(s):
    s = s.strip().upper()
    m = re.fullmatch(r"([A-Z]{3})[-_]?(\d{1,3})", s)
    return f"{m.group(1)}-{int(m.group(2)):03d}" if m else s


train["SKU"] = train["SKU_ID"].map(canon_sku)
print("distinct SKU after canonicalisation:", train["SKU"].nunique())
print("canonical SKUs not in master:", sorted(set(train["SKU"]) - set(sku["SKU_ID"])))
print("raw SKU_ID values not already canonical:", (train["SKU_ID"] != train["SKU"]).sum())

REG = {"india": "India", "asia pacific": "Asia Pacific", "apac": "Asia Pacific", "asia-pacific": "Asia Pacific",
       "europe": "Europe", "eu": "Europe", "latin america": "Latin America", "latam": "Latin America",
       "latin-america": "Latin America", "north america": "North America", "n. america": "North America",
       "na": "North America", "middle east & africa": "Middle East & Africa", "middle east and africa": "Middle East & Africa",
       "me&a": "Middle East & Africa", "mea": "Middle East & Africa"}
train["Reg"] = train["Region"].fillna("").str.strip().str.lower().map(REG)
print("Region raw non-canonical (excluding null):", (train["Region"].notna() & (train["Region"] != train["Reg"])).sum(), " null region:", train["Region"].isna().sum())

CH = {"direct oem": "Direct OEM", "direct-oem": "Direct OEM", "oem direct": "Direct OEM", "tier-1 distributor": "Tier-1 Distributor",
      "tier 1 distributor": "Tier-1 Distributor", "t1 distributor": "Tier-1 Distributor", "aftermarket": "Aftermarket",
      "after-market": "Aftermarket", "export": "Export"}
train["Ch"] = train["Sales_Channel"].str.strip().str.lower().map(CH)
print("Channel unmapped:", train["Ch"].isna().sum(), " non-canonical raw:", (train["Sales_Channel"] != train["Ch"]).sum())

CUST = sorted(test["Customer_Name"].unique())
print("canonical customers (from test):", CUST)


def canon_cust(s):
    s2 = re.sub(r"\s+", " ", s.strip()).replace(" Inc.", "")
    low = {c.lower(): c for c in CUST}
    if s2.lower() in low:
        return low[s2.lower()]
    m = difflib.get_close_matches(s2.title(), CUST, n=1, cutoff=0.85)
    return m[0] if m else s2


cm = {c: canon_cust(c) for c in train["Customer_Name"].unique()}
train["Cust"] = train["Customer_Name"].map(cm)
print("customers after canonicalisation:", train["Cust"].nunique(), sorted(train["Cust"].unique()))
print("rows with non-canonical customer label:", (train["Customer_Name"] != train["Cust"]).sum())

u = train["Units_Sold"].fillna("").str.replace(",", "", regex=False).str.strip()
train["U"] = pd.to_numeric(u.replace({"-": np.nan, "": np.nan}), errors="coerce")
train["P"] = pd.to_numeric(train["Unit_Price_USD"])
train["R"] = pd.to_numeric(train["Revenue_USD"], errors="coerce")
print("Units_Sold with thousands comma:", train["Units_Sold"].fillna("").str.contains(",").sum(), " '-' values:", (train["Units_Sold"] == "-").sum())
print("Units null after parse:", train["U"].isna().sum(), " non-integer:", (train["U"].notna() & (train["U"] % 1 != 0)).sum())

h("dedup on Record_ID (keep latest Load_Timestamp)")
train["LT"] = lt
dd = train.sort_values("LT").drop_duplicates("Record_ID", keep="last").copy()
print("rows:", len(train), "->", len(dd))
k = dd.groupby(["Dp", "SKU", "Reg"], dropna=False).size()
print("distinct Date-SKU-Region keys (null region kept as own key):", len(k), " keys with >1 row:", (k > 1).sum())
dd_nr = dd[dd["Reg"].notna()]
k2 = dd_nr.groupby(["Dp", "SKU", "Reg"]).size()
print("non-null region: keys", len(k2), " multi-row keys:", (k2 > 1).sum(), " max:", k2.max())
multi = dd_nr.set_index(["Dp", "SKU", "Reg"]).loc[k2[k2 > 1].index].reset_index()
print(multi[["Record_ID", "Date", "SKU_ID", "Region", "Cust", "Ch", "U", "P", "R", "Load_Timestamp"]].head(12).to_string())
# can null-region rows be recovered by Record_ID neighbourhood or by SKU-customer?
nr = dd[dd["Reg"].isna()]
sc_reg = dd_nr.groupby(["SKU", "Cust"])["Reg"].agg(lambda x: x.mode().iat[0])
nreg = dd_nr.groupby(["SKU", "Cust"])["Reg"].nunique()
rec = nr.join(nreg.rename("nreg"), on=["SKU", "Cust"])
print("null-region rows:", len(nr), " where SKU+Customer maps to exactly one region:", (rec["nreg"] == 1).sum())
fill = nr.join(sc_reg.rename("RegFill"), on=["SKU", "Cust"])
fk = fill.groupby(["Dp", "SKU", "RegFill"]).size()
clash = fk.index.isin(k2.index)
print("null-region rows whose filled key already exists:", clash.sum())

h("Family / BU / description vs master")
mj = dd.merge(sku, left_on="SKU", right_on="SKU_ID", how="left", suffixes=("", "_m"))
print("Product_Family null:", mj["Product_Family"].isna().sum(), " non-null but != master:", (mj["Product_Family"].notna() & (mj["Product_Family"] != mj["Product_Family_m"])).sum())
print("Business_Unit != master:", (mj["Business_Unit"] != mj["Business_Unit_m"]).sum())
bad = mj[mj["Business_Unit"] != mj["Business_Unit_m"]]
print(bad.groupby(["Product_Family_m", "Business_Unit", "Business_Unit_m"]).size())
print("SKU_Description null:", mj["SKU_Description"].isna().sum(), " non-null != master:", (mj["SKU_Description"].notna() & (mj["SKU_Description"] != mj["SKU_Description_m"])).sum())
ex = mj[mj["SKU_Description"].notna() & (mj["SKU_Description"] != mj["SKU_Description_m"])][["SKU", "Dp", "SKU_Description", "SKU_Description_m"]]
print(ex.drop_duplicates(["SKU_Description"]).head(8).to_string())
print("months of description mismatch:", ex["Dp"].dt.strftime("%Y-%m").value_counts().sort_index().head(10).to_dict(), "first:", ex["Dp"].min(), "last:", ex["Dp"].max())
mj["L"] = pd.to_datetime(mj["Launch_Date"], format="%Y-%m")
mj["E"] = pd.to_datetime(mj["EOL_Date"], format="%Y-%m")
aft = (mj["Dp"] > mj["E"]) & (mj["U"] > 0)
bef = (mj["Dp"] < mj["L"]) & (mj["U"] > 0)
print("sales after EOL rows:", aft.sum(), " before launch rows:", bef.sum())
print(mj.loc[bef, ["SKU", "Launch_Date", "Lifecycle_Status"]].drop_duplicates().to_string(), mj.loc[bef, "Dp"].min(), mj.loc[bef, "Dp"].max())
eol = sku[sku["EOL_Date"].notna()]
for _, r in eol.iterrows():
    sub = dd[dd["SKU"] == r["SKU_ID"]]
    nz = sub[sub["U"] > 0]
    print(f"  EOL SKU {r['SKU_ID']} status={r['Lifecycle_Status']} EOL={r['EOL_Date']} replaced_by={sku.loc[sku['Replaces_SKU']==r['SKU_ID'],'SKU_ID'].tolist()} last_nonzero_sale={nz['Dp'].max().strftime('%Y-%m') if len(nz) else None} rows={len(sub)}")
for _, r in sku[sku["Replaces_SKU"].notna()].iterrows():
    print(f"  successor {r['SKU_ID']} launch={r['Launch_Date']} status={r['Lifecycle_Status']} replaces={r['Replaces_SKU']} power={r['Powertrain_Application']}")

h("Units / price / revenue errors")
x = dd[dd["U"].notna() & dd["R"].notna()].copy()
x["ratio"] = x["R"] / (x["U"] * x["P"])
x["med"] = dd[dd["U"] > 0].groupby(["SKU", "Reg"])["U"].median().reindex(pd.MultiIndex.from_frame(x[["SKU", "Reg"]])).values
for rv in [0.01, 0.1, 10]:
    s = x[np.isclose(x["ratio"], rv, rtol=0.02)]
    print(f"ratio {rv}: rows {len(s)}, median U/series_median {np.nanmedian(s['U'] / s['med']):.2f}")
print("negative units rows:", (dd["U"] < 0).sum(), " negative units with negative revenue:", ((dd["U"] < 0) & (dd["R"] < 0)).sum())
print("negative units: abs value median vs series median:", np.nanmedian((-dd.loc[dd['U'] < 0, 'U']) / x.set_index(x.index)['med'].reindex(dd.index[dd['U'] < 0])))
print("price zero rows:", (dd["P"] == 0).sum(), " of which units>0:", ((dd["P"] == 0) & (dd["U"] > 0)).sum(), " units==0:", ((dd["P"] == 0) & (dd["U"] == 0)).sum())
print("units zero rows:", (dd["U"] == 0).sum(), " of which price>0:", ((dd["U"] == 0) & (dd["P"] > 0)).sum())
pp = dd[dd["P"] > 0].copy()
pp["Yr"] = pp["Dp"].dt.year
pp["r"] = pp["P"] / pp.groupby(["SKU", "Yr"])["P"].transform("median")
print("price x100 rows (ratio 50-150):", ((pp["r"] > 50) & (pp["r"] < 150)).sum(), " price x10 (2-50):", ((pp["r"] > 2) & (pp["r"] < 50)).sum())
for lo, hi, nm in [(1.03, 1.09, "+6%"), (0.91, 0.97, "-6%"), (0.8, 0.9, "-10..-20%")]:
    s = pp[(pp["r"] > lo) & (pp["r"] < hi)]
    print(f"price {nm} vs SKU-year median: rows {len(s)} by year-month top:", s["Dp"].dt.strftime("%Y-%m").value_counts().head(8).to_dict())
yr_med = pp[(pp["r"] > 0.97) & (pp["r"] < 1.03)].groupby(["SKU", "Yr"])["P"].median().unstack()
print("median YoY list-price change by year (%):", (yr_med.pct_change(axis=1).median() * 100).round(2).to_dict())
# price differs by region within SKU-month?
pm = pp[(pp["r"] > 0.5) & (pp["r"] < 2)].groupby(["SKU", "Dp"])["P"].nunique()
print("SKU-months with >1 price across regions (excluding x10/x100):", (pm > 1).sum(), "of", len(pm))

h("Series after canonicalisation")
g = dd_nr.groupby(["SKU", "Reg", "Dp"])["U"].sum(min_count=1).reset_index()
ser = g.groupby(["SKU", "Reg"])
s = ser.agg(first=("Dp", "min"), last=("Dp", "max"), n=("Dp", "nunique"), zeros=("U", lambda v: (v == 0).sum()))
s["span"] = (s["last"].dt.year - s["first"].dt.year) * 12 + s["last"].dt.month - s["first"].dt.month + 1
s["gaps"] = s["span"] - s["n"]
print("series:", len(s))
print(s[["n", "span", "gaps", "zeros"]].describe().round(2))
print("series with >=1 missing month inside span:", (s["gaps"] > 0).sum(), " total missing months:", s["gaps"].sum())
print("series ending before 2026-10:", (s["last"] < "2026-10-01").sum(), " starting after 2019-01:", (s["first"] > "2019-01-01").sum())
print("start month counts (top):", s["first"].dt.strftime("%Y-%m").value_counts().head(8).to_dict())
print("series per region:", s.reset_index()["Reg"].value_counts().to_dict())
print("zero share of rows:", round((g["U"] == 0).mean() * 100, 2), "%")
# missing months concentrated?
full = []
for (a, b), grp in g.groupby(["SKU", "Reg"]):
    idx = pd.date_range(grp["Dp"].min(), grp["Dp"].max(), freq="MS")
    miss = idx.difference(grp["Dp"])
    full.extend(miss)
fm = pd.Series(pd.DatetimeIndex(full)).dt.strftime("%Y-%m").value_counts()
print("missing (gap) months by month, top 12:", fm.head(12).to_dict())
# intermittency classes: ADI/CV2 on full span, missing -> 0 (treated as no order for classification only)
cls = {}
for key, grp in g.dropna(subset=["U"]).groupby(["SKU", "Reg"]):
    v = grp.set_index("Dp")["U"].clip(lower=0)
    v = v.reindex(pd.date_range(v.index.min(), v.index.max(), freq="MS"), fill_value=0)
    nz = v[v > 0]
    if len(nz) < 2:
        cls[key] = "insufficient"
        continue
    adi = len(v) / len(nz)
    cv2 = (nz.std() / nz.mean()) ** 2
    cls[key] = "smooth" if adi < 1.32 and cv2 < 0.49 else "erratic" if adi < 1.32 else "intermittent" if cv2 < 0.49 else "lumpy"
cs = pd.Series(cls)
print("Syntetos-Boylan classes:", cs.value_counts().to_dict())
# ordering cycle: share of zero months per series
zr = (s["zeros"] / s["n"])
print("series with zero share >= 0.4:", (zr >= 0.4).sum(), " >= 0.6:", (zr >= 0.6).sum())

h("Test coverage vs cleaned train")
ts = test.groupby(["SKU_ID", "Region"]).agg(n=("Date", "size"), first=("Date", "min"), last=("Date", "max"), cust=("Customer_Name", "first"), ch=("Sales_Channel", "first"))
ts.index.names = ["SKU", "Reg"]
tj = ts.join(s[["n", "last"]].rename(columns={"n": "hist_n", "last": "hist_last"}), how="left")
print("test series:", len(ts), " with no cleaned history:", tj["hist_n"].isna().sum())
print(tj[tj["hist_n"].isna()].to_string())
print("test series with history < 24 months:", (tj["hist_n"] < 24).sum(), " < 12:", (tj["hist_n"] < 12).sum())
print("test series with fewer than 19 rows:", (ts["n"] < 19).sum())
print(ts[ts["n"] < 19].to_string())
print("cleaned train series not in test:", len(s.index.difference(ts.index)))
nt = s.loc[s.index.difference(ts.index)]
print("  their last month counts:", nt["last"].dt.strftime("%Y-%m").value_counts().head(10).to_dict())
print("test series by region:", ts.reset_index()["Reg"].value_counts().to_dict())
# customer / channel in test vs last customer in train
last = dd_nr.sort_values("Dp").groupby(["SKU", "Reg"]).agg(lc=("Cust", "last"), lch=("Ch", "last"), ncust=("Cust", "nunique"))
cj = ts.join(last, how="inner")
print("test series whose customer differs from last train customer:", (cj["cust"] != cj["lc"]).sum(), " channel differs:", (cj["ch"] != cj["lch"]).sum())
print("train series with >1 customer over history:", (last["ncust"] > 1).sum())
# customer switches: month of change
sw = dd_nr.sort_values("Dp").groupby(["SKU", "Reg"])["Cust"].apply(lambda v: (v != v.shift()).sum() - 1)
print("series with customer change events:", (sw > 0).sum())

h("Stockouts vs cleaned train")
agg = dd_nr.groupby(["Dp", "SKU", "Reg"])["U"].sum(min_count=1).reset_index()
stk["Dp"] = pd.to_datetime(stk["Date"], format="%Y-%m")
sj = stk.merge(agg, left_on=["Dp", "SKU_ID", "Region"], right_on=["Dp", "SKU", "Reg"], how="left")
print("stockout rows:", len(stk), " matched train:", sj["U"].notna().sum(), " no train row:", sj["U"].isna().sum())
m = sj["U"].notna()
print("Shipped == train Units:", (sj.loc[m, "Shipped_Units"] == sj.loc[m, "U"]).sum(), " differs:", (sj.loc[m, "Shipped_Units"] != sj.loc[m, "U"]).sum())
print("uplift if replace with Requested: total Requested - Shipped on matched rows:", int((sj.loc[m, "Requested_Units"] - sj.loc[m, "Shipped_Units"]).sum()))
fr = stk["Shipped_Units"] / (stk["Requested_Units"] + stk["Carried_In_Units"]) * 100
dif = fr - stk["Fill_Rate_Pct"]
print("Fill_Rate recomputed minus file: describe", dif.describe().round(2).to_dict())
fr2 = stk["Shipped_Units"] / stk["Requested_Units"] * 100
print("Fill_Rate vs Shipped/Requested only, |diff|>0.15:", ((fr2 - stk["Fill_Rate_Pct"]).abs() > 0.15).sum())
print("ELA rows 2021-03..2022-09:", ((stk["SKU_ID"].str[:3] == "ELA") & (stk["Dp"] >= "2021-03-01") & (stk["Dp"] <= "2022-09-01")).sum())
# ELA in train during chip shortage: share of ELA series-months covered by stockout file
ela = agg[(agg["SKU"].str[:3] == "ELA") & (agg["Dp"] >= "2021-03-01") & (agg["Dp"] <= "2022-09-01")]
print("ELA train series-months in 2021-03..2022-09:", len(ela))

h("Macro cleaning facts")
mac["Dp"] = pd.to_datetime(mac["Date"], format="%Y-%m")
print("duplicate rows on Date:", mac["Date"].duplicated().sum(), " fully identical:", mac.duplicated().sum(), mac.loc[mac["Date"].duplicated(keep=False), "Date"].tolist())
print("null cells per row:", mac[mac.isna().any(axis=1)][["Date"]].assign(cols=mac[mac.isna().any(axis=1)].apply(lambda r: [c for c in mac.columns if pd.isna(r[c])], axis=1)).to_string())
apy = pd.to_numeric(mac["Auto_Production_YoY_Pct"])
print("Auto_Production_YoY_Pct 2019 values:", apy[mac["Year"] == "2019"].tolist())
print("PMI outlier:", mac.loc[pd.to_numeric(mac["ISM_Manufacturing_PMI"]) < 20, ["Date", "ISM_Manufacturing_PMI"]].values.tolist())
print("EV_Adoption_Index by year (mean):", mac.assign(v=pd.to_numeric(mac["EV_Adoption_Index"])).groupby("Year")["v"].mean().round(1).to_dict())

h("Demand by region/family/year (cleaned, dedup)")
dd_nr2 = dd_nr.copy()
dd_nr2["Yr"] = dd_nr2["Dp"].dt.year
print(pd.pivot_table(dd_nr2, index="Reg", columns="Yr", values="U", aggfunc="sum").round(0).to_string())
fam = dd_nr2.merge(sku[["SKU_ID", "Product_Family", "Powertrain_Application"]], left_on="SKU", right_on="SKU_ID", suffixes=("_raw", ""))
print(pd.pivot_table(fam, index="Product_Family", columns="Yr", values="U", aggfunc="sum").round(0).to_string())
print(pd.pivot_table(fam, index="Powertrain_Application", columns="Yr", values="U", aggfunc="sum").round(0).to_string())
print("units by channel:", dd_nr2.groupby("Ch")["U"].sum().round(0).to_dict())
print("total units (dedup, canonical, region known):", dd_nr2["U"].sum())
print("month-of-year mean units index:", (dd_nr2.groupby(dd_nr2["Dp"].dt.month)["U"].sum() / dd_nr2.groupby(dd_nr2["Dp"].dt.month)["U"].sum().mean()).round(3).to_dict())
mt = dd_nr2.groupby("Dp")["U"].sum()
print("2022-09..2023-02 monthly totals:", mt["2022-09-01":"2023-02-01"].to_dict())

h("Mismatch classification: revenue ratio vs price ratio vs units ratio")
y = x.copy()
y["Yr"] = y["Dp"].dt.year
y["pr"] = y["P"] / y[y["P"] > 0].groupby(["SKU", "Yr"])["P"].transform("median")
y["ur"] = y["U"] / y["med"]
def b(v, cuts):
    for lo, hi, nm in cuts:
        if lo <= v < hi:
            return nm
    return "other"
cuts = [(0.005, 0.02, "x0.01"), (0.05, 0.2, "x0.1"), (0.5, 2, "x1"), (5, 20, "x10"), (50, 200, "x100")]
mm = y[~np.isclose(y["ratio"], 1, rtol=0.005) & (y["U"] != 0)]
mm = mm.assign(rb=mm["ratio"].map(lambda v: b(v, cuts)), pb=mm["pr"].map(lambda v: b(v, cuts)), ub=mm["ur"].map(lambda v: b(v, cuts)))
print(pd.crosstab([mm["rb"], mm["pb"]], mm["ub"]))
pz = y[(y["P"] == 0) & (y["U"] > 0)]
print("price 0 with units>0: revenue>0:", (pz["R"] > 0).sum(), " revenue==0:", (pz["R"] == 0).sum())
comma = train.loc[train["Units_Sold"].fillna("").str.contains(","), "Record_ID"]
cy = y[y["Record_ID"].isin(comma)]
print("comma units rows: ratio buckets", cy["ratio"].map(lambda v: b(v, cuts)).value_counts().to_dict(), " unit ratio buckets", cy["ur"].map(lambda v: b(v, cuts)).value_counts().to_dict())
big = y[(y["ur"] > 20) & np.isclose(y["ratio"], 1, rtol=0.005)]
print("units >20x series median with consistent revenue (real large orders?):", len(big))
print(big[["Date", "SKU", "Reg", "Cust", "U", "med"]].head(10).to_string())
p10 = y[(y["pr"] > 5) & (y["pr"] < 20)]
print("price ~x10 rows:", len(p10), " revenue consistent with U*P:", np.isclose(p10["ratio"], 1, rtol=0.005).sum(), " price ratio median:", round(p10["pr"].median(), 2), " by region:", p10["Reg"].value_counts().to_dict())
p100 = y[(y["pr"] > 50) & (y["pr"] < 200)]
print("price ~x100 rows:", len(p100), " revenue ratio ~0.01:", np.isclose(p100["ratio"], 0.01, rtol=0.02).sum(), " by region:", p100["Reg"].value_counts().to_dict())

h("Stockout extra checks")
den = stk["Requested_Units"] + stk["Carried_In_Units"]
print("rows with Requested+Carried_In == 0:", (den == 0).sum(), " of which Shipped==0:", ((den == 0) & (stk["Shipped_Units"] == 0)).sum())
frc = stk["Shipped_Units"] / den.where(den > 0) * 100
print("computable rows:", frc.notna().sum(), " within 0.15pp:", ((frc - stk["Fill_Rate_Pct"]).abs() <= 0.15).sum(), " median (file - recomputed) pp:", round((stk["Fill_Rate_Pct"] - frc).median(), 2))
print("Stockout_Days describe:", stk["Stockout_Days"].describe().round(2).to_dict())

h("Extra: master BU contradiction and Q1-2022 low prices")
print(sku[(sku["Product_Family"] == "Precision Machined Parts") & (sku["Business_Unit"] != "Advanced Manufacturing")][["SKU_ID", "Product_Family", "Business_Unit"]].to_string())
lowp = pp[(pp["r"] > 0.8) & (pp["r"] < 0.9)]
print("low-price rows by region:", lowp["Reg"].value_counts(dropna=False).to_dict(), " by month:", lowp["Dp"].dt.strftime("%Y-%m").value_counts().to_dict())
print("rows with Month column != Date month, distribution of (Month - Date month):", ((pd.to_numeric(train["Month"]) - train["Dp"].dt.month) % 12)[pd.to_numeric(train["Month"]) != train["Dp"].dt.month].value_counts().to_dict())
semi = stk[stk["Reason"] == "Semiconductor allocation"]
print("semiconductor rows by family prefix:", semi["SKU_ID"].str[:3].value_counts().to_dict(), " date range:", semi["Date"].min(), semi["Date"].max())
