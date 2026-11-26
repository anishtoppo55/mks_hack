import pandas as pd, numpy as np
from dashboard import data as d, analysis as a
h = d.load_history(); f = d.load_forecast()
yoy = a.family_yoy(h); macro = d.load_macro(); bl = d.load_macro_best_lag(); cm = a.covid_months(h)
for ind in ["ISM_Manufacturing_PMI","Auto_Production_YoY_Pct"]:
    s = a.macro_sensitivity(yoy, macro, bl, ind, cm)
    print(s.to_string())
k = d.series_keys(h, f)
print("series with >1 channel/customer:", (k.groupby(["SKU_ID","Region"]).size()>1).sum())
print("covid months:", cm.min(), cm.max(), len(cm))
sp = d.load_series_profile(); print("Months_Since_Last_Order" in sp.columns, len(sp))
fc = f[["SKU_ID","Region"]].drop_duplicates(); print("forecast series", len(fc))
