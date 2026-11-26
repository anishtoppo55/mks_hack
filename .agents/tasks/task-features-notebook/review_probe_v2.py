"""Review v2 probes for 04_features outputs (run from workspace root with .venv/bin/python)."""
import json
import re

import numpy as np
import pandas as pd

D = "data/processed/"
tr = pd.read_parquet(D + "features_train.parquet")
ft = pd.read_parquet(D + "features_test.parquet")
pc = pd.read_parquet(D + "features_pc_uplift.parquet")
KEY = ["Origin", "Date", "SKU_ID", "Region", "h"]

print("== 1. uplift coverage")
ela_tr = tr[tr["Product_Family"] == "Electrical Assemblies"]
ela_te = ft[ft["Product_Family"] == "Electrical Assemblies"]
print("pc rows", len(pc), "ela train", len(ela_tr), "ela test", len(ela_te), "origins", pc["Origin"].nunique())
exp_keys = pd.concat([ela_tr[KEY], ela_te[KEY]], ignore_index=True)
print("keys equal in order:", exp_keys.astype(str).equals(pc[KEY].astype(str)))
print("pc columns not in train:", [c for c in pc.columns if c not in tr.columns])
print("pc columns:", len(pc.columns))
# history columns in train that are NOT in pc table (would be left on mask definition after swap)
hist_like = ["momentum_3_12", "yoy_12", "months_since_customer_switch", "months_from_last_order_t", "phase_on",
             "level_si_12", "level_si_3", "y_same_month", "y_same_month_mean2", "pred_sku_level", "frc_total_12",
             "frc_share", "cold_split_share", "family_lead_macro", "si_region_t", "si_famreg_t"]
print("history-derived cols missing from pc:", [c for c in hist_like if c not in pc.columns])

# do any non-ELA rows differ under uplift? (cross-series features like frc_share / pred_sku_level / si)
print("== 2. dtype/category consistency pc vs train")
for c in pc.columns:
    if c in tr.columns and str(pc[c].dtype) != str(tr[c].dtype):
        print("dtype differs", c, pc[c].dtype, tr[c].dtype)
if hasattr(pc["SB_Class_24"], "cat"):
    print("pc SB cats", list(pc["SB_Class_24"].cat.categories), "train", list(tr["SB_Class_24"].cat.categories))

print("== 3. SB_Class_24 distribution")
print("train", tr.drop_duplicates(["Origin", "SKU_ID", "Region"])["SB_Class_24"].value_counts().to_dict())
print("test", ft.drop_duplicates(["SKU_ID", "Region"])["SB_Class_24"].value_counts().to_dict())
tf = ft.drop_duplicates(["SKU_ID", "Region"])
print("too_few_orders vs has_history (test):", pd.crosstab(tf["SB_Class_24"], tf["has_history"]).to_dict())

print("== 4. n_known_12 vs roll_mean_12 consistency (rows with n_known_12==0 but roll_mean_12 finite)")
s = tr.drop_duplicates(["Origin", "SKU_ID", "Region"])
bad = s[(s["n_known_12"] == 0) & s["roll_mean_12"].notna()]
print("bad:", len(bad))
bad2 = s[(s["n_known_12"] > 0) & s["roll_mean_12"].isna()]
print("bad2:", len(bad2))

print("== 5. year")
print("year in train:", sorted(tr["year"].unique().tolist()), "test:", sorted(ft["year"].unique().tolist()))

print("== 6. dashes in notebook")
nb = json.load(open("notebooks/04_features.ipynb"))
n_dash = 0
for c in nb["cells"]:
    src = "".join(c["source"])
    if re.search("[\u2013\u2014]", src):
        n_dash += 1
        print("dash in", c["cell_type"], src[:80])
print("cells with em/en dash:", n_dash)
errs = [o for c in nb["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
print("error outputs:", len(errs))

print("== 7. Result notes mention year / too_few_orders / 155,017")
md = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
for kw in ["155,017", "too_few_orders", "year", "only exists for origins"]:
    print(kw, md.count(kw))
for m in re.finditer(r"[^.\n]*\byear\b[^.\n]*drop[^.\n]*|[^.\n]*drop[^.\n]*\byear\b[^.\n]*", md):
    print("  >", m.group(0).strip()[:220])
