"""Review v2 probe: partial periods on real files, YoY what-if compounding, filtered timelines."""
import numpy as np
import pandas as pd

from dashboard import analysis as a
from dashboard import charts
from dashboard import data as d

root = d.data_root()
hist = d.load_history(root)
sm = d.load_sku_master(root)
fc = d.forecast_revenue(d.load_forecast(root), d.price_reference(hist), sm)
keys = d.series_keys(hist, fc)
for freq in ("QS", "YS"):
    tl = d.timeline(hist, fc, freq=freq)
    p = tl[tl["Partial"]]
    print(freq, "partials:")
    print(p[["Part", "Date", "Months", "Plot_Date", "Units_Demand", "P50", "Revenue", "Revenue_P50"]].to_string())
    fig = charts.timeline_figure(tl, "revenue")
    print(" revenue trace modes:", [t.mode for t in fig.data], [list(t.marker.symbol or []) for t in fig.data])

# SKU whose history starts late, at YS
first = hist[hist["Units_Demand"].notna()].groupby("SKU_ID", observed=True)["Date"].min()
late = first[first > "2020-06-01"].sort_values()
print("late starts:", {k: f"{v:%Y-%m}" for k, v in late.tail(5).items()})
if len(late):
    sku = str(late.index[0])
    tl = d.timeline(hist, fc, d.Filters(skus=(sku,)), freq="YS", keys=keys)
    print(sku, tl[["Part", "Date", "Months", "Partial", "Units_Demand", "P50"]].to_string())

# what-if YoY indicator, as the page computes it
yoy = a.family_yoy(hist)
macro = d.load_macro(root)
bl = d.load_macro_best_lag(root)
cov = a.covid_months(hist)
for ind in ("Auto_Production_YoY_Pct", "ISM_Manufacturing_PMI"):
    sens = a.macro_sensitivity(yoy, macro, bl, ind, exclude=cov)
    used = sens[sens["Survives"]]
    adj = a.apply_shift(fc, used, -3.0)
    print(ind, "P50", round(fc["P50"].sum()), "->", round(adj["P50"].sum()),
          "factors", sorted(adj["Factor"].round(4).unique())[:6])
    print(used[["Product_Family", "Lag", "Slope", "N"]].to_string())
