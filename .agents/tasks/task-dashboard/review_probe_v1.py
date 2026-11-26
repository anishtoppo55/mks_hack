import pandas as pd, numpy as np
from dashboard import data as d
h = d.load_history(); f0 = d.load_forecast(); sm = d.load_sku_master()
f = d.forecast_revenue(f0, d.price_reference(h), sm)
k = d.series_keys(h, f)
for c in d.DIMENSIONS: print(c, "nan-string in keys:", (k[c]=="nan").sum(), "NaN in hist:", h[c].isna().sum() if c in h else None)
# revenue continuity
h26 = h[h.Date>="2026-01-01"]
print("2026 Revenue_USD / (Units_Sold*List_Price):", h26.Revenue_USD.sum()/(h26.Units_Sold*h26.List_Price_USD).sum())
tl = d.timeline(h, f)
print(tl[(tl.Date>="2026-07-01")&(tl.Date<="2027-02-01")][["Date","Part","Units_Sold","Units_Demand","Revenue","P50","Revenue_P50"]])
# rev per unit
print("hist rev/unit 2026:", h26.Revenue_USD.sum()/h26.Units_Sold.sum(), " fc rev/unit:", f.Revenue_P50.sum()/f.P50.sum())
# regional list price variation
lp = h[h.Date>="2026-01-01"].groupby(["SKU_ID"],observed=True)["List_Price_USD"].agg(["min","max"])
print("SKUs with >1% list price spread across 2026 rows:", ((lp["max"]/lp["min"]-1)>0.01).sum(), "of", len(lp))
print("price sources:", f.Price_Source.value_counts().to_dict())
print("mismatch attrs:", f0.attrs)
m = pd.read_parquet("data/processed/macro_clean.parquet"); print(list(m.columns))
