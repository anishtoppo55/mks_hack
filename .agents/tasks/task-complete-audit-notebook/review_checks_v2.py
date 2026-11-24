"""Reviewer spot checks for audit.ipynb (v2). Runs notebook code (minus export) then probes v1-fix claims."""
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
pr = g["price_rows"]
units, price, revenue, is_latest = g["units"], g["price"], g["revenue"], g["is_latest"]

# 1. Surcharge recount: how many H2-2022 dedup rows with price > 0 exist, and where do they fall?
h2 = pr["Month_Key"].between(202207, 202212)
print("H2-2022 dedup price>0 rows:", h2.sum())
print("  buckets:", pr.loc[h2, "Price_Bucket"].value_counts().to_dict())
print("  +6% outside H2-2022:", ((pr["Price_Bucket"] == "1.03-1.09 (+6%)") & ~h2).sum())

# Independent recount: H2 price / H1 median of same SKU (no fallback)
h1 = pr["Month_Key"].between(202201, 202206)
h1_med = pr[h1].groupby("SKU")["Price"].median()
r = pr.loc[h2, "Price"] / pr.loc[h2, "SKU"].map(h1_med)
print("independent H2/H1-median in 1.03-1.09:", r.between(1.03, 1.09).sum(),
      "| SKUs without H1 rows:", pr.loc[h2, "SKU"].map(h1_med).isna().sum())
print("  ratio quantiles:", r.quantile([0.01, 0.5, 0.99]).round(4).to_dict())

# How did problem.md / old method get 5,046? full-year median
full = pr[pr["Year"] == 2022].groupby("SKU")["Price"].median()
r_full = pr.loc[h2, "Price"] / pr.loc[h2, "SKU"].map(full)
print("old full-year-median method, H2 rows in 1.03-1.09:", r_full.between(1.03, 1.09).sum())

# 2. Fallback usage
fallback_skus = set(pr.loc[pr["Year"] == 2022, "SKU"]) - set(h1_med.index)
print("2022 SKUs using fallback (no H1 rows):", len(fallback_skus), sorted(fallback_skus)[:10])

# 3. Rebuildable units check
rb = units.isna() & revenue.notna() & (price > 0)
print("rebuildable units dedup:", (rb & is_latest).sum(), "raw:", rb.sum())
print("units missing dedup:", (units.isna() & is_latest).sum())
p0 = units.isna() & revenue.notna() & (price == 0)
print("units missing, price 0 dedup:", (p0 & is_latest).sum(), "| revenue 0:", (p0 & is_latest & (revenue == 0)).sum())
# rebuildable rows whose revenue/price ratio looks scaled (x10 India etc.) -> rebuilt units would be fine; but price x100 rows?
rb_d = rb & is_latest
pb = pr["Price_Bucket"].reindex(units.index)
print("rebuildable rows in price buckets:", pb[rb_d].value_counts().to_dict())

# 4. Negative units flagged
ra = g["revenue_audit"]
print("revenue_audit flags:", ra["Flag"].value_counts().to_dict())

# 5. Price ref contamination: share of 'error' rows in H1-2022 per SKU reference
low = pr["Price_Bucket"] == "0.8-0.9 (10-20% low)"
print("low-bucket share of H1-2022 rows:", round((low & h1).sum() / h1.sum(), 4))

# 6. Issue register / summary
ir = pd.read_csv("../reports/audit/issue_register.csv")
print(ir.shape)
print(ir.to_string()[:4000])

# 7. Are the H2-2022 ~1 rows the fallback SKUs?
one = h2 & (pr["Price_Bucket"] == "~1")
print("H2 ~1 rows:", one.sum(), "| in fallback SKUs:", pr.loc[one, "SKU"].isin(fallback_skus).sum(),
      "| fallback-SKU H2 rows total:", (h2 & pr["SKU"].isin(fallback_skus)).sum())
lm = g["sku"].set_index("SKU_ID")["Launch_Date"]
print("fallback SKU launch dates:", {s: lm.get(s) for s in sorted(fallback_skus)})
