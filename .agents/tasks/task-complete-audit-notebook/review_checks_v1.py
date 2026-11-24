"""Reviewer spot checks for audit.ipynb (v1). Runs notebook code (minus export) then probes claims."""
import json, os, io, contextlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir(os.path.join(os.path.dirname(__file__), "../../../notebooks"))
nb = json.load(open("audit.ipynb"))
g = {"display": lambda *a, **k: None}
for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    if "exports = {" in src:
        continue
    with contextlib.redirect_stdout(io.StringIO()):
        exec(src, g)
    plt.close("all")

pd, np = g["pd"], g["np"]
units, price, revenue, ratio = g["units"], g["price"], g["revenue"], g["ratio"]
is_latest, train = g["is_latest"], g["train"]

neg = units < 0
print("negative-unit rows with positive ratio:", (ratio[neg] > 0).sum(), "of", neg.sum())
print("negative-unit rows by bucket:", g["revenue_bucket"][neg].value_counts().to_dict())

rm = revenue.isna()
print("revenue missing:", rm.sum(), "| units also missing:", (rm & units.isna()).sum(),
      "| units present:", (rm & units.notna()).sum())
print("revenue missing & units missing, dedup:", (rm & units.isna() & is_latest).sum())

pr = g["price_rows"]
b = pr[pr["Price_Bucket"] == "0.9-0.97"]
print("0.9-0.97 bucket rows:", len(b), "| by year:", b["Year"].value_counts().sort_index().to_dict())
b22 = b[b["Year"] == 2022]
print("  2022 by month:", (b22["Month_Key"] % 100).value_counts().sort_index().to_dict())
print("  ratio quantiles:", b["Price_Ratio"].quantile([0.05, 0.5, 0.95]).round(3).to_dict())
print("other buckets:", pr["Price_Bucket"].value_counts().to_dict())

# Region-missing train rows vs stockouts with no train row
stk = g["stk"]
stk_has_row = g["stk_has_row"]
nr = pd.DataFrame({"Month_Key": g["train_month_key"], "SKU_ID": g["train_sku"]})[is_latest & g["train_region"].isna()]
nr_keys = set(zip(nr["Month_Key"], nr["SKU_ID"]))
stk_mk = (g["stk_parts"]["year"] * 100 + g["stk_parts"]["month"]).astype(int)
no_row = ~stk_has_row
hits = [(m, s) in nr_keys for m, s in zip(stk_mk[no_row], stk.loc[no_row, "SKU_ID"])]
print("stockout rows with no train row:", no_row.sum(), "| same SKU+month has a null-region train row:", sum(hits))
print("stockout label check: SKU not in master", (~stk["SKU_ID"].isin(g["master_sku_set"])).sum(),
      "| region not clean", (~stk["Region"].isin(set(g["REGION_MAP"].values()))).sum())

# MEA start and 2020-04 macro claim
mk = g["train_month_key"]
print("first MEA month:", mk[g["train_region"] == "Middle East & Africa"].min())
mac = g["mac"]
print(mac.loc[mac["New_Vehicle_Orders_Index"].idxmin(), "Date"], mac.loc[mac["Industrial_Util_Rate_Pct"].idxmin(), "Date"])

# units x100 / x10 split versus ratio buckets
lr = g["log_ratio"]
print("ratio ~0.01 dedup that are price x100:",
      (g["revenue_bucket"].eq("~0.01") & is_latest).sum(),
      "| price-x100 rows inside ~0.01:", g["revenue_bucket"].loc[g["price_x100"].index].value_counts().to_dict())

# 'NA' region: keep_default_na=False check, and ' India' spacing
print("raw 'NA' region rows:", (g["raw"]["train"]["Region"].str.strip() == "NA").sum())
# Load-lag check uses Date month; month-mismatch rows lag
print("lag for month-mismatch rows:", g["load_lag_months"][g["month_mismatch"]].value_counts().to_dict())
