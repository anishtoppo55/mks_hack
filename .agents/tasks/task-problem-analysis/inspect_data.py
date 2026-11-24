"""Profile all student_data CSVs. Run from workspace root:
python3 .agents/tasks/task-problem-analysis/inspect_data.py > .agents/tasks/task-problem-analysis/inspect_output.txt
"""
import re
import numpy as np
import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_rows", 200)
D = "student_data/"


def h(t):
    print("\n" + "=" * 100 + "\n" + t + "\n" + "=" * 100)


def basic(df, name):
    h(f"{name}: shape {df.shape}")
    print(df.dtypes)
    print("\nnulls:\n", df.isna().sum())
    print("\nnunique:\n", df.nunique())
    print("\nhead:\n", df.head(3))


train = pd.read_csv(D + "train.csv", dtype=str, keep_default_na=False, na_values=[""])
test = pd.read_csv(D + "test.csv", dtype=str, keep_default_na=False, na_values=[""])
sub = pd.read_csv(D + "sample_submission.csv")
sku = pd.read_csv(D + "sku_master.csv", dtype=str, keep_default_na=False, na_values=[""])
stk = pd.read_csv(D + "inventory_stockouts.csv")
ev = pd.read_csv(D + "events_calendar.csv", dtype=str, keep_default_na=False, na_values=[""])
mac = pd.read_csv(D + "macro_indicators.csv", dtype=str, keep_default_na=False, na_values=[""])

# ---------------------------------------------------------------- TRAIN
basic(train, "train.csv")
h("train: Date formats")
fmt = train["Date"].fillna("<NA>").map(lambda s: re.sub(r"\d", "9", s))
print(fmt.value_counts())
print("examples of non YYYY-MM:", train.loc[fmt != "9999-99", "Date"].drop_duplicates().head(30).tolist())


def parse_month(s):
    if pd.isna(s):
        return pd.NaT
    s = str(s).strip()
    for f in ("%Y-%m", "%Y/%m", "%m/%Y", "%Y-%m-%d", "%d/%m/%Y", "%b-%Y", "%b %Y", "%Y%m"):
        try:
            return pd.to_datetime(s, format=f).to_period("M").to_timestamp()
        except Exception:
            pass
    try:
        return pd.to_datetime(s).to_period("M").to_timestamp()
    except Exception:
        return pd.NaT


train["Date_p"] = train["Date"].map(parse_month)
print("unparseable dates:", train["Date_p"].isna().sum())
print("Date min/max:", train["Date_p"].min(), train["Date_p"].max())
print("distinct months:", train["Date_p"].nunique())

h("train: Year/Month vs Date disagreement")
yr = pd.to_numeric(train["Year"], errors="coerce")
mo = pd.to_numeric(train["Month"], errors="coerce")
print("Year non-numeric/null:", yr.isna().sum(), " Month non-numeric/null:", mo.isna().sum())
bad_y = (yr != train["Date_p"].dt.year) & yr.notna()
bad_m = (mo != train["Date_p"].dt.month) & mo.notna()
print("Year disagrees:", bad_y.sum(), " Month disagrees:", bad_m.sum(), " either:", (bad_y | bad_m).sum())
print(train.loc[bad_y | bad_m, ["Date", "Year", "Month"]].head(10))

h("train: Record_ID duplicates")
vc = train["Record_ID"].value_counts()
print("Record_ID null:", train["Record_ID"].isna().sum())
print("distinct Record_ID:", train["Record_ID"].nunique())
print("Record_IDs appearing >1:", (vc > 1).sum(), " extra rows:", (vc[vc > 1] - 1).sum())
print("max repeats:", vc.max())
dup = train[train["Record_ID"].isin(vc[vc > 1].index)].sort_values(["Record_ID", "Load_Timestamp"])
cols_cmp = ["Date", "SKU_ID", "Region", "Units_Sold", "Unit_Price_USD", "Revenue_USD", "Customer_Name"]
g = dup.groupby("Record_ID")
for c in cols_cmp:
    print(f"  dup groups differing in {c}:", (g[c].nunique(dropna=False) > 1).sum())
print("  dup groups differing in Load_Timestamp:", (g["Load_Timestamp"].nunique() > 1).sum())
print(dup.head(8))
full_dup = train.duplicated(subset=[c for c in train.columns if c not in ("Date_p",)]).sum()
print("fully identical rows:", full_dup)

h("train: Load_Timestamp")
lt = pd.to_datetime(train["Load_Timestamp"], errors="coerce")
print("unparseable:", lt.isna().sum(), " min/max:", lt.min(), lt.max())

h("train: categorical labels raw value counts")
for c in ["Region", "Sales_Channel", "Product_Family", "Business_Unit"]:
    print(f"\n--- {c}")
    print(train[c].fillna("<NA>").value_counts())
print("\n--- Customer_Name (top 60)")
cvc = train["Customer_Name"].fillna("<NA>").value_counts()
print("distinct raw:", len(cvc))
print(cvc.head(60))
norm = train["Customer_Name"].fillna("").str.strip().str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True).str.replace(r"\s+", " ", regex=True)
print("distinct after strip/lower/punct:", norm.nunique())
print("\n--- Family -> BU mapping raw")
print(train.groupby("Product_Family")["Business_Unit"].unique())

h("train: SKU_ID format")
skufmt = train["SKU_ID"].fillna("<NA>").map(lambda s: re.sub(r"\d", "9", s))
print(skufmt.value_counts().head(20))
print("examples nonstandard:", train.loc[~train["SKU_ID"].fillna("").str.match(r"^[A-Z]{3}-\d{3}$"), "SKU_ID"].drop_duplicates().head(20).tolist())
train["SKU_c"] = train["SKU_ID"].fillna("").str.strip().str.upper()
print("distinct SKU raw:", train["SKU_ID"].nunique(), " after strip/upper:", train["SKU_c"].nunique())
print("SKU prefix counts:", train["SKU_c"].str[:3].value_counts().to_dict())
print("family per prefix:")
print(train.groupby(train["SKU_c"].str[:3])["Product_Family"].nunique())

h("train: numeric columns")
for c in ["Units_Sold", "Unit_Price_USD", "Revenue_USD"]:
    x = pd.to_numeric(train[c], errors="coerce")
    nonnum = train[c].notna() & x.isna()
    print(f"\n{c}: null {train[c].isna().sum()}, non-numeric {nonnum.sum()} e.g. {train.loc[nonnum, c].unique()[:10].tolist()}")
    print(x.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99, .999]))
    print("negatives:", (x < 0).sum(), " zeros:", (x == 0).sum(), " non-integer:", ((x % 1) != 0).sum() if c == "Units_Sold" else "")
train["U"] = pd.to_numeric(train["Units_Sold"], errors="coerce")
train["P"] = pd.to_numeric(train["Unit_Price_USD"], errors="coerce")
train["R"] = pd.to_numeric(train["Revenue_USD"], errors="coerce")
print("\nzero share of Units_Sold:", round((train["U"] == 0).mean() * 100, 2), "%")

h("train: Units x Price vs Revenue")
m = train[["U", "P", "R"]].notna().all(axis=1)
diff = (train["U"] * train["P"] - train["R"]).abs()
tol = np.maximum(0.02, 0.005 * train["R"].abs())
mis = m & (diff > tol)
print("rows with all three:", m.sum(), " mismatching:", mis.sum())
ratio = (train["R"] / (train["U"] * train["P"]))[mis]
print("ratio R/(U*P) on mismatches describe:\n", ratio.describe())
print("ratio rounded value counts top:\n", ratio.round(2).value_counts().head(15))

h("train: price consistency per SKU-year")
train["Yr"] = train["Date_p"].dt.year
pp = train[train["P"] > 0]
med = pp.groupby(["SKU_c", "Yr"])["P"].transform("median")
r = pp["P"] / med
print("rows with price/median(SKU,year) ratio:")
for lo, hi in [(0, 0.005), (0.005, 0.02), (0.02, 0.5), (0.5, 0.95), (0.95, 1.05), (1.05, 2), (2, 50), (50, 150), (150, 1e9)]:
    print(f"  [{lo},{hi}): {((r >= lo) & (r < hi)).sum()}")
print("most common off ratios:\n", r[(r < 0.95) | (r > 1.05)].round(2).value_counts().head(15))
nreg = pp.groupby(["SKU_c", "Yr"])["P"].nunique()
print("SKU-years with >1 distinct price:", (nreg > 1).sum(), "of", len(nreg))
# within year: price change month (surcharge)
pp2 = pp[(r > 0.95) & (r < 1.05)]
mm = pp2.groupby(["SKU_c", "Yr", pp2["Date_p"].dt.month])["P"].median().reset_index()
print("SKU-year-month medians differing from Jan by >0.5%: computed below")
jan = mm.groupby(["SKU_c", "Yr"])["P"].transform("first")
print("count:", ((mm["P"] / jan - 1).abs() > 0.005).sum(), "of", len(mm))

h("train: key uniqueness Date-SKU-Region")
train["Reg_c"] = train["Region"].fillna("").str.strip()
k = train.groupby(["Date_p", "SKU_c", "Reg_c"]).size()
print("distinct keys (raw region):", len(k), " keys with >1 row:", (k > 1).sum(), " max rows/key:", k.max())
dedup = train.sort_values("Load_Timestamp").drop_duplicates("Record_ID", keep="last")
print("rows after Record_ID dedup:", len(dedup))
k2 = dedup.groupby(["Date_p", "SKU_c", "Reg_c"]).size()
print("after dedup: distinct keys", len(k2), " keys>1:", (k2 > 1).sum())

h("train: series and intermittency (after Record_ID dedup, raw labels stripped)")
ser = dedup.groupby(["SKU_c", "Reg_c"])
print("distinct SKU-Region series:", ser.ngroups)
s = ser.agg(first=("Date_p", "min"), last=("Date_p", "max"), n=("Date_p", "nunique"),
            zeros=("U", lambda x: (x == 0).sum()), tot=("U", "sum"))
s["span"] = ((s["last"].dt.year - s["first"].dt.year) * 12 + s["last"].dt.month - s["first"].dt.month + 1)
s["missing_in_span"] = s["span"] - s["n"]
s["nz"] = s["n"] - s["zeros"]
print(s[["n", "span", "missing_in_span", "zeros", "nz"]].describe())
print("series ending before 2026-10:", (s["last"] < "2026-10-01").sum())
print("series starting after 2019-01:", (s["first"] > "2019-01-01").sum())
# ADI / CV2 classification on nonzero months over full span
cls = []
for key, grp in dedup[dedup["U"].notna()].groupby(["SKU_c", "Reg_c"]):
    g2 = grp.groupby("Date_p")["U"].sum()
    idx = pd.date_range(g2.index.min(), g2.index.max(), freq="MS")
    g2 = g2.reindex(idx, fill_value=0)
    nz = g2[g2 > 0]
    if len(nz) < 2:
        cls.append("insufficient")
        continue
    adi = len(g2) / len(nz)
    cv2 = (nz.std() / nz.mean()) ** 2
    cls.append("smooth" if adi < 1.32 and cv2 < 0.49 else "erratic" if adi < 1.32 else "intermittent" if cv2 < 0.49 else "lumpy")
print("Syntetos-Boylan class counts (missing months treated as 0):", pd.Series(cls).value_counts().to_dict())

h("train: monthly totals (dedup)")
mt = dedup.groupby("Date_p")["U"].agg(["sum", "size"])
print(mt.to_string())
print("\nannual units:", dedup.groupby("Yr")["U"].sum().to_dict())
print("\nunits by region:", dedup.groupby("Reg_c")["U"].sum().sort_values().to_dict())
print("first month by region:", dedup.groupby("Reg_c")["Date_p"].min().to_dict())

h("train: outliers (units > 10x series median of nonzero)")
dd = dedup[dedup["U"] > 0].copy()
dd["med"] = dd.groupby(["SKU_c", "Reg_c"])["U"].transform("median")
print("rows >5x median:", (dd["U"] > 5 * dd["med"]).sum(), " >10x:", (dd["U"] > 10 * dd["med"]).sum(), " >100x:", (dd["U"] > 100 * dd["med"]).sum())
print(dd.loc[dd["U"] > 10 * dd["med"], ["Date", "SKU_ID", "Region", "Customer_Name", "U", "med"]].head(15))

h("train vs sku_master")
sku["SKU_c"] = sku["SKU_ID"].str.strip().str.upper()
ts, ms = set(train["SKU_c"]), set(sku["SKU_c"])
print("train SKUs not in master:", len(ts - ms), sorted(ts - ms)[:20])
print("master SKUs not in train:", len(ms - ts), sorted(ms - ts)[:20])
mj = dedup.merge(sku[["SKU_c", "Launch_Date", "EOL_Date", "Lifecycle_Status", "Product_Family"]].rename(columns={"Product_Family": "PF_m"}), on="SKU_c", how="left")
mj["L"] = pd.to_datetime(mj["Launch_Date"], format="%Y-%m", errors="coerce")
mj["E"] = pd.to_datetime(mj["EOL_Date"], format="%Y-%m", errors="coerce")
aft = (mj["Date_p"] > mj["E"]) & (mj["U"] > 0)
bef = (mj["Date_p"] < mj["L"]) & (mj["U"] > 0)
print("rows with sales after EOL:", aft.sum(), " SKUs:", mj.loc[aft, "SKU_c"].nunique())
print("rows with sales before Launch:", bef.sum(), " SKUs:", mj.loc[bef, "SKU_c"].nunique())
print("rows where train family != master family (raw):", (mj["Product_Family"].str.strip() != mj["PF_m"]).sum())

# ---------------------------------------------------------------- TEST
basic(test, "test.csv")
test["Dp"] = pd.to_datetime(test["Date"], format="%Y-%m")
print("date min/max:", test["Dp"].min(), test["Dp"].max(), " months:", test["Dp"].nunique())
print("duplicate Date-SKU-Region:", test.duplicated(["Date", "SKU_ID", "Region"]).sum())
ts_ser = test.groupby(["SKU_ID", "Region"]).size()
print("SKU-Region series:", len(ts_ser), " rows/series describe:\n", ts_ser.describe())
print("distinct SKUs:", test["SKU_ID"].nunique(), " regions:", test["Region"].value_counts().to_dict())
print("channels:", test["Sales_Channel"].value_counts().to_dict())
print("families:", test["Product_Family"].value_counts().to_dict())
print("rows per month:\n", test["Date"].value_counts().sort_index().to_string())
trs = s.reset_index()[["SKU_c", "Reg_c", "n", "last"]]
tt = ts_ser.reset_index().merge(trs, left_on=["SKU_ID", "Region"], right_on=["SKU_c", "Reg_c"], how="left")
print("test series with no train history (exact clean labels):", tt["n"].isna().sum())
print("test series with <12 months train history:", (tt["n"] < 12).sum())
print("test series whose train history ends before 2026-01:", (tt["last"] < "2026-01-01").sum())
new_sku = set(test["SKU_ID"]) - ts
print("test SKUs not in train:", len(new_sku), sorted(new_sku))
print("test SKUs not in master:", len(set(test["SKU_ID"]) - ms))
print("test customers:", test["Customer_Name"].nunique(), " not in raw train:", sorted(set(test["Customer_Name"]) - set(train["Customer_Name"].dropna())))
print("test regions not in raw train:", set(test["Region"]) - set(train["Region"].dropna()))
cpr = test.groupby(["SKU_ID", "Region"])["Customer_Name"].nunique()
print("test series with >1 customer over horizon:", (cpr > 1).sum())

# ---------------------------------------------------------------- SUBMISSION
basic(sub, "sample_submission.csv")
print(sub)

# ---------------------------------------------------------------- SKU MASTER
basic(sku, "sku_master.csv")
print("duplicate SKU_ID:", sku["SKU_ID"].duplicated().sum(), sku.loc[sku["SKU_ID"].duplicated(keep=False)])
for c in ["Product_Family", "Business_Unit", "Powertrain_Application", "Lifecycle_Status", "Size_Class"]:
    print(f"\n{c}:", sku[c].value_counts(dropna=False).to_dict())
print("\nfamily x powertrain:\n", pd.crosstab(sku["Product_Family"], sku["Powertrain_Application"]))
L = pd.to_datetime(sku["Launch_Date"], format="%Y-%m", errors="coerce")
E = pd.to_datetime(sku["EOL_Date"], format="%Y-%m", errors="coerce")
print("launch min/max:", L.min(), L.max(), " unparseable launch:", (sku["Launch_Date"].notna() & L.isna()).sum())
print("EOL min/max:", E.min(), E.max(), " EOL non-null:", E.notna().sum())
fw0, fw1 = pd.Timestamp("2026-11-01"), pd.Timestamp("2028-05-01")
print("launch in forecast window:", ((L >= fw0) & (L <= fw1)).sum(), sku.loc[(L >= fw0) & (L <= fw1), ["SKU_ID", "Launch_Date", "Replaces_SKU", "Lifecycle_Status"]].to_string())
print("EOL in forecast window:", ((E >= fw0) & (E <= fw1)).sum())
print("EOL before 2026-11:", (E < fw0).sum())
print("Replaces_SKU non-null:", sku["Replaces_SKU"].notna().sum())
rep = sku[sku["Replaces_SKU"].notna()]
print("Replaces_SKU not in master:", (~rep["Replaces_SKU"].isin(sku["SKU_ID"])).sum())
print("chains (replaced SKU itself replaces something):", rep["Replaces_SKU"].isin(rep["SKU_ID"]).sum())
print("status vs dates crosstab:")
sku["has_EOL"] = E.notna()
sku["EOL_past"] = E < fw0
sku["launch_future"] = L >= fw0
print(pd.crosstab(sku["Lifecycle_Status"], [sku["has_EOL"], sku["EOL_past"]]))
print(pd.crosstab(sku["Lifecycle_Status"], sku["launch_future"]))
# test rows after EOL / before launch
tj = test.merge(sku[["SKU_ID", "Launch_Date", "EOL_Date"]], on="SKU_ID", how="left")
tL = pd.to_datetime(tj["Launch_Date"], format="%Y-%m", errors="coerce")
tE = pd.to_datetime(tj["EOL_Date"], format="%Y-%m", errors="coerce")
print("test rows after EOL:", (tj["Dp"] > tE).sum(), " before launch:", (tj["Dp"] < tL).sum())
# description mismatch
dm = dedup[["SKU_c", "SKU_Description"]].drop_duplicates().merge(sku[["SKU_c", "SKU_Description"]], on="SKU_c", suffixes=("_t", "_m"))
print("SKU description variants in train differing from master:", (dm["SKU_Description_t"] != dm["SKU_Description_m"]).sum())

# ---------------------------------------------------------------- STOCKOUTS
basic(stk, "inventory_stockouts.csv")
stk["Dp"] = pd.to_datetime(stk["Date"], format="%Y-%m", errors="coerce")
print("date min/max:", stk["Dp"].min(), stk["Dp"].max(), " unparseable:", stk["Dp"].isna().sum())
print("dup Date-SKU-Region:", stk.duplicated(["Date", "SKU_ID", "Region"]).sum())
lost_calc = stk["Requested_Units"] + stk["Carried_In_Units"] - stk["Shipped_Units"] - stk["Backordered_Units"]
print("Lost_Units formula mismatches:", (lost_calc != stk["Lost_Units"]).sum())
fr = stk["Shipped_Units"] / (stk["Requested_Units"] + stk["Carried_In_Units"]) * 100
print("Fill_Rate mismatches (>0.15pp):", ((fr - stk["Fill_Rate_Pct"]).abs() > 0.15).sum())
print("Reason:", stk["Reason"].value_counts(dropna=False).to_dict())
print("by year:", stk["Dp"].dt.year.value_counts().sort_index().to_dict())
print("by region:", stk["Region"].value_counts().to_dict())
print("by family prefix:", stk["SKU_ID"].str[:3].value_counts().to_dict())
print("totals: requested", stk["Requested_Units"].sum(), " shipped", stk["Shipped_Units"].sum(), " lost", stk["Lost_Units"].sum(), " backordered", stk["Backordered_Units"].sum())
print("fill rate describe:\n", stk["Fill_Rate_Pct"].describe())
print("reason x year:\n", pd.crosstab(stk["Reason"], stk["Dp"].dt.year))
agg_tr = dedup.groupby(["Date_p", "SKU_c", "Reg_c"])["U"].sum().reset_index()
sj = stk.merge(agg_tr, left_on=["Dp", "SKU_ID", "Region"], right_on=["Date_p", "SKU_c", "Reg_c"], how="left")
print("stockout rows with no matching train row:", sj["U"].isna().sum())
mtch = sj["U"].notna()
print("matching rows where Shipped == train units:", (sj.loc[mtch, "U"] == sj.loc[mtch, "Shipped_Units"]).sum(), "of", mtch.sum())
print("next-month carried-in == prev backordered check:")
st2 = stk.sort_values("Dp").copy()
st2["nextD"] = st2["Dp"] + pd.offsets.MonthBegin(1)
nx = st2.merge(stk, left_on=["nextD", "SKU_ID", "Region"], right_on=["Dp", "SKU_ID", "Region"], suffixes=("", "_n"))
print("  consecutive pairs:", len(nx), " carried_in_n == backordered:", (nx["Carried_In_Units_n"] == nx["Backordered_Units"]).sum())
print("rows with Carried_In>0:", (stk["Carried_In_Units"] > 0).sum())

# ---------------------------------------------------------------- EVENTS
basic(ev, "events_calendar.csv")
print("Start_Date formats:", ev["Start_Date"].map(lambda s: re.sub(r"\d", "9", str(s))).value_counts().to_dict())
print("End_Date formats:", ev["End_Date"].fillna("<NA>").map(lambda s: re.sub(r"\d", "9", str(s))).value_counts().to_dict())
print("Event_Type:", ev["Event_Type"].value_counts().to_dict())
print("Scope_Type:", ev["Scope_Type"].value_counts().to_dict())
ev["S"] = ev["Start_Date"].map(parse_month)
ev["E"] = ev["End_Date"].map(parse_month)
infw = (ev["S"] <= fw1) & ((ev["E"].isna()) | (ev["E"] >= fw0))
print("events touching forecast window:", infw.sum())
print(ev.loc[infw, ["Event_ID", "Start_Date", "End_Date", "Scope_Type", "Scope_Value", "Event_Type", "Description"]].to_string())
print("\nALL EVENTS:")
print(ev[["Event_ID", "Start_Date", "End_Date", "Scope_Type", "Scope_Value", "Event_Type", "Description"]].to_string())

# ---------------------------------------------------------------- MACRO
basic(mac, "macro_indicators.csv")
mac["Dp"] = mac["Date"].map(parse_month)
print("Date formats:", mac["Date"].map(lambda s: re.sub(r"\d", "9", str(s))).value_counts().to_dict())
print("date min/max:", mac["Dp"].min(), mac["Dp"].max(), " distinct:", mac["Dp"].nunique(), " dup dates:", mac["Dp"].duplicated().sum())
full = pd.date_range("2019-01-01", "2028-05-01", freq="MS")
print("missing months:", sorted(set(full) - set(mac["Dp"].dropna())))
for c in mac.columns[3:11]:
    x = pd.to_numeric(mac[c], errors="coerce")
    nn = mac[c].notna() & x.isna()
    print(f"\n{c}: null {mac[c].isna().sum()}, non-numeric {nn.sum()} {mac.loc[nn, c].tolist()[:5]}")
    print("  ", x.describe().round(3).to_dict())
    z = (x - x.rolling(7, center=True, min_periods=3).median()).abs()
    sc = x.diff().abs().median()
    out = z > 8 * sc if sc > 0 else z > 0
    print("   spikes vs rolling median:", mac.loc[out, ["Date", c]].values.tolist())
apy = pd.to_numeric(mac["Auto_Production_YoY_Pct"], errors="coerce")
print("\nAuto_Production_YoY_Pct |x|<1 (fraction-like):", (apy.abs() < 1).sum(), " |x|>=1:", (apy.abs() >= 1).sum())
print(mac[["Date", "Auto_Production_YoY_Pct"]].iloc[::6].T)
print("\nfull macro table:")
print(mac.drop(columns=["Dp"]).to_string())
