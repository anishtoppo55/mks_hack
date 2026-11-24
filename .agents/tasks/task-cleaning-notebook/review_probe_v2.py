"""Review v2 probes for 02_cleaning outputs. Run from workspace root."""
import json
import re

import pandas as pd

P = "data/processed/"
cm = pd.read_parquet(P + "clean_monthly.parquet")
reg = pd.read_csv(P + "anomaly_register.csv", dtype=str, keep_default_na=False)
stk = pd.read_parquet(P + "stockouts_clean.parquet")
KEY = ["Date", "SKU_ID", "Region"]

print("== columns", len(cm.columns), "Demand_Status" in cm.columns)
print("== n_source_rows", cm.n_source_rows.value_counts().to_dict())

print("\n== observed sold / zero demand breakdown")
od = cm[(cm.Units_Status == "observed") & (cm.Demand_Status == "zero_order")]
print(len(od), "backorder_adjusted", int(od.Backorder_Adjusted.sum()), "stockout", int(od.Is_Stockout.sum()),
      "both", int((od.Backorder_Adjusted & od.Is_Stockout).sum()))
so = od[od.Is_Stockout].merge(stk[KEY + ["Requested_Units", "Carried_In_Units", "Shipped_Units"]], on=KEY)
print("stockout ones: requested==0", int((so.Requested_Units == 0).sum()), "carried>0", int((so.Carried_In_Units > 0).sum()))
zo = cm[(cm.Units_Status == "zero_order") & (cm.Demand_Status == "observed")]
print("zero sold / observed demand:", len(zo), "stockout", int(zo.Is_Stockout.sum()))

print("\n== unknown_units flags")
u = cm[cm.Units_Status == "unknown_units"]
print(len(u), "ERP", int(u.Is_ERP_Migration.sum()), "LZO", int(u.Likely_Zero_Order.sum()),
      "both", int((u.Is_ERP_Migration & u.Likely_Zero_Order).sum()))
print("LZO total in grid", int(cm.Likely_Zero_Order.sum()), "ERP total in grid", int(cm.Is_ERP_Migration.sum()))
print("Units_From_Stockout & was ERP-window LatAm:",
      int((cm.Units_From_Stockout & (cm.Region == "Latin America") & cm.Date.between("2023-03-01", "2023-05-01")).sum()))

print("\n== collision")
c = reg[(reg.Issue_ID == "7") & reg.Action.str.startswith("Dropped")]
print(c[["Record_ID", "Date", "SKU_ID", "Region", "New_Value", "Action"]].to_string())
print(cm[(cm.SKU_ID == "PMP-007") & (cm.Region == "Europe") & cm.Date.between("2019-01-01", "2019-03-01")][
    KEY + ["Units_Sold", "Units_Demand", "n_source_rows", "Is_Stockout"]].to_string())
print("collision key in stockouts:", int(((stk.SKU_ID == "PMP-007") & (stk.Region == "Europe") & (stk.Date == "2019-01-01")).sum()))
print("Region_Recovered rows", int(cm.Region_Recovered.sum()))
print("issue 7 register rows", int((reg.Issue_ID == "7").sum()), "actions", reg[reg.Issue_ID == "7"].Action.value_counts().to_dict())

print("\n== totals")
print("Units_Sold", cm.Units_Sold.sum(), "Units_Demand", cm.Units_Demand.sum())

print("\n== notebook markdown: dashes / globals read inside functions")
nb = json.load(open("notebooks/02_cleaning.ipynb"))
md = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
print("em/en dashes:", md.count("\u2014") + md.count("\u2013"))
print("summary mentions 383 ERP:", "383 ERP migration, flagged" in md)
for c in nb["cells"]:
    s = "".join(c["source"])
    for m in re.finditer(r"global (\w+(?:, \w+)*)", s):
        print("global in cell:", s.splitlines()[0][:60], "->", m.group(1))
