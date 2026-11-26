"""Executive overview: units and revenue from history into forecast, mix, headline 19-month forecast."""
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard import charts
from dashboard import data as d
from dashboard.views import filter_note, granularity, partial_note, pct, units, usd

MIX_DIMENSIONS = {"Product family": "Product_Family", "Region": "Region", "Sales channel": "Sales_Channel"}


def forecast_kpis(ctx, h: pd.DataFrame, f: pd.DataFrame) -> None:
    """Headline 19-month forecast for the filters and the published model facts."""
    hl = d.headline(f, h)
    st.subheader(f"Headline forecast, {d.FORECAST_START:%Y-%m} to {d.FORECAST_END:%Y-%m} ({hl['months']} months)")
    c = st.columns(5)
    c[0].metric("Forecast P10 (19 months)", units(hl["P10"]))
    c[1].metric("Forecast P50 (19 months)", units(hl["P50"]),
                delta=pct(hl["change"], signed=True) if hl["change"] is not None else None,
                delta_description="vs last 19 months of demand" if hl["change"] is not None else None)
    c[2].metric("Forecast P90 (19 months)", units(hl["P90"]))
    c[3].metric("P50 revenue at 2026 prices", usd(hl["Revenue_P50"]))
    c[4].metric("Demand, last 19 months of history", units(hl["history_demand"]))

    run = ctx.run()
    st.caption(f"Model facts from outputs/runs/run_log.csv, run `{run['run_id']}` (finished {run['finished']}), "
               "all series:")
    m = st.columns(5)
    m[0].metric("WAPE backtest (pooled 3 folds)", pct(run["WAPE_backtest"]))
    m[1].metric("WAPE holdout (2025-03)", pct(run["WAPE_holdout"]))
    m[2].metric("Bias backtest", pct(run["bias_backtest"], signed=True))
    m[3].metric("Bias holdout", pct(run["bias_holdout"], signed=True))
    m[4].metric("Seasonal-naive WAPE backtest", pct(run["snaive_backtest"]))


def history_kpis(h: pd.DataFrame) -> None:
    """Last 12 months of history vs the 12 months before."""
    end = d.HISTORY_END
    last = h[h["Date"] > end - pd.DateOffset(months=12)]
    prev = h[(h["Date"] <= end - pd.DateOffset(months=12)) & (h["Date"] > end - pd.DateOffset(months=24))]
    dem, dem_prev = float(last["Units_Demand"].sum()), float(prev["Units_Demand"].sum())
    rev, rev_prev = float(last["Revenue_USD"].sum()), float(prev["Revenue_USD"].sum())
    st.subheader(f"History, last 12 months to {end:%Y-%m}")
    c = st.columns(5)
    c[0].metric("Demand (unconstrained), 12 months", units(dem),
                delta=pct(dem / dem_prev - 1, signed=True) if dem_prev else None, delta_description="vs prior 12 months")
    c[1].metric("Units sold, 12 months", units(float(last["Units_Sold"].sum())))
    c[2].metric("Revenue, 12 months", usd(rev),
                delta=pct(rev / rev_prev - 1, signed=True) if rev_prev else None, delta_description="vs prior 12 months")
    c[3].metric("Series (SKU x region)", units(h[["SKU_ID", "Region"]].drop_duplicates().shape[0]))
    c[4].metric("History", f"{h['Date'].min():%Y-%m} to {h['Date'].max():%Y-%m}")


def mix(h: pd.DataFrame, f: pd.DataFrame, part: str) -> None:
    """Share by family, region and channel: last n months of history vs first n months of forecast."""
    st.subheader("Mix by family, region and channel")
    c1, c2 = st.columns(2)
    months = c1.segmented_control("Window", [12, 19], default=12, required=True, key=f"exec_mix_window_{part}",
                                  format_func=lambda n: f"{n} months")
    measure = c2.segmented_control("Measure", ["Units", "Revenue"], default="Units", required=True,
                                   key=f"exec_mix_measure_{part}")
    months = months or 12
    start = d.HISTORY_END - pd.DateOffset(months=months - 1)
    end = d.FORECAST_START + pd.DateOffset(months=months - 1)
    hh = h[h["Date"] >= start]
    ff = f[f["Date"] <= end]
    hcol, fcol = ("Revenue_USD", "Revenue_P50") if measure == "Revenue" else ("Units_Demand", "P50")
    hist_label = f"History {start:%Y-%m} to {d.HISTORY_END:%Y-%m}"
    fc_label = f"Forecast P50 {d.FORECAST_START:%Y-%m} to {end:%Y-%m}"
    cols = st.columns(3)
    for col, (label, dim) in zip(cols, MIX_DIMENSIONS.items()):
        parts = []
        for frame, value, name in ((hh, hcol, hist_label), (ff, fcol, fc_label)):
            g = frame.groupby(dim, observed=True)[value].sum().rename("Value").reset_index()
            total = g["Value"].sum()
            g["Share"] = g["Value"] / total if total else 0.0
            g["Period"] = name
            parts.append(g)
        m = pd.concat(parts, ignore_index=True)
        if m.empty or m["Value"].sum() == 0:
            col.info(f"No {label.lower()} data for the filters.")
            continue
        fig = px.bar(m, x="Share", y=dim, color="Period", barmode="group", orientation="h",
                     hover_data={"Value": ":,.0f", "Share": ":.1%"}, title=label,
                     color_discrete_sequence=[charts.HISTORY_COLOR, charts.FORECAST_COLOR])
        fig.update_layout(xaxis_tickformat=".0%", yaxis_title="", legend=dict(orientation="h", y=-0.3, title=""),
                          margin=dict(t=40, b=10), height=380)
        col.plotly_chart(fig, key=f"exec_mix_{part}_{dim}")


def render(ctx, part: str = "prediction") -> None:
    """part 'training' leads with history KPIs, 'prediction' with the headline forecast."""
    st.title("Executive overview")
    filter_note(ctx)
    h = ctx.filtered(ctx.frame("history"))
    f = ctx.filtered(ctx.frame("forecast"))
    if h.empty and f.empty:
        st.info("No history or forecast rows match the filters. Change or reset the filters in the sidebar.")
        return

    if part == "training":
        if h.empty:
            st.info("No history rows match the filters (forecast-only series).")
        else:
            history_kpis(h)
    else:
        forecast_kpis(ctx, h, f)

    st.subheader("Units and revenue, history into forecast")
    freq = granularity(f"exec_gran_{part}")
    tl = ctx.timeline(freq)
    st.plotly_chart(charts.timeline_figure(tl, "units", "Units: demand and sales history, forecast P50 with P10-P90"),
                    key=f"exec_units_{part}")
    st.plotly_chart(charts.timeline_figure(tl, "revenue", "Revenue: history and forecast P50 at 2026 prices"),
                    key=f"exec_revenue_{part}")
    partial_note(tl, freq)
    fallback = int((f["Price_Source"] != "history").sum()) if "Price_Source" in f else 0
    st.caption("Forecast revenue = forecast units x last 2026 list price per SKU (no price change after 2026). "
               f"{fallback:,} forecast rows use the predecessor or family price (cold-start SKUs).")
    mix(h, f, part)
