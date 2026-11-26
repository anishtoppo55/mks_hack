"""What-if (prediction): sensitivity estimate of the forecast to a shift in one macro indicator."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import analysis, charts
from dashboard import context as cx
from dashboard import data as d
from dashboard.views import filter_note, pct, units

DEFAULT_INDICATOR = "ISM_Manufacturing_PMI"
DEFAULT_SHIFT = -3.0


def figure(base: pd.DataFrame, adj: pd.DataFrame, hist: pd.DataFrame, label: str) -> go.Figure:
    """History demand, base P50 and adjusted P50 (with adjusted P10-P90 band) on one axis."""
    b = base.groupby("Date")[["P10", "P50", "P90"]].sum().reset_index()
    a = adj.groupby("Date")[["P10", "P50", "P90"]].sum().reset_index()
    h = hist.groupby("Date", observed=True)["Units_Demand"].sum().reset_index()
    h = h[h["Date"] >= d.HISTORY_END - pd.DateOffset(months=35)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=a["Date"], y=a["P90"], line=dict(width=0), showlegend=False, name="Adjusted P90"))
    fig.add_trace(go.Scatter(x=a["Date"], y=a["P10"], fill="tonexty", fillcolor="rgba(142, 68, 173, 0.15)",
                             line=dict(width=0), name="Adjusted P10-P90"))
    fig.add_trace(go.Scatter(x=h["Date"], y=h["Units_Demand"], name="Units_Demand (history)",
                             line=dict(color=charts.HISTORY_COLOR)))
    fig.add_trace(go.Scatter(x=b["Date"], y=b["P50"], name="Base P50 (r5_level model)",
                             line=dict(color=charts.FORECAST_COLOR)))
    fig.add_trace(go.Scatter(x=a["Date"], y=a["P50"], name=f"Adjusted P50 ({label})",
                             line=dict(color="#8e44ad", dash="dash")))
    fig.update_layout(hovermode="x unified", yaxis_title="Units", margin=dict(t=60, b=10),
                      legend=dict(orientation="h", y=-0.25))
    return charts.mark_forecast(fig)


def render(ctx) -> None:
    st.title("What-if: macro shift")
    filter_note(ctx)
    st.warning("Sensitivity estimate outside the model. The published r5_level forecast is not re-run: the app fits "
               "a simple regression on history and scales the filtered P10/P50/P90 by it.")
    macro = ctx.frame("macro")
    inds = [c for c in macro.columns if c not in ("Date", "Year", "Month")]
    c1, c2, c3 = st.columns([2, 2, 1])
    indicator = c1.selectbox("Indicator", inds, index=inds.index(DEFAULT_INDICATOR) if DEFAULT_INDICATOR in inds
                             else 0, key="whatif_indicator")
    shift = c2.slider("Shift from 2026-11 (points)", -10.0, 10.0, DEFAULT_SHIFT, 0.5, key="whatif_shift")
    only_survivors = c3.checkbox("Only families whose lag survives the EDA checks", value=True,
                                 key="whatif_survivors")

    sens = cx.sensitivity(ctx.root, indicator)
    used = sens[sens["Survives"]] if only_survivors else sens
    f = ctx.filtered(ctx.frame("forecast"))
    if f.empty:
        st.info("No forecast rows match the filters. Change or reset the filters in the sidebar.")
        return
    adj = analysis.apply_shift(f, used, shift)
    base_total, adj_total = float(f["P50"].sum()), float(adj["P50"].sum())
    c = st.columns(4)
    c[0].metric("Base P50 (19 months)", units(base_total))
    c[1].metric("Adjusted P50 (19 months)", units(adj_total))
    c[2].metric("Change in P50", units(adj_total - base_total),
                pct(adj_total / base_total - 1, signed=True) if base_total else None)
    c[3].metric("Adjusted P10 to P90", f"{units(float(adj['P10'].sum()))} to {units(float(adj['P90'].sum()))}")

    label = f"{indicator} {shift:+g}"
    st.plotly_chart(figure(f, adj, ctx.filtered(ctx.frame("history")), label), key="whatif_chart")

    st.subheader("Per-family coefficient")
    st.caption(
        "For each family: OLS of like-for-like log YoY Units_Demand on the indicator's 12-month change "
        f"({', '.join(sorted(analysis.YOY_INDICATORS))}: its level) at the family's Best_Lag_ExCOVID from "
        "reports/eda/macro_best_lag.csv. Months flagged Is_COVID in clean_monthly, and the 12 months after them, "
        "are left out. Factor = exp(Slope x shift), applied from 2026-11 + lag. For "
        f"{', '.join(sorted(analysis.YOY_INDICATORS))} the shift lowers or raises YoY growth in every month, so the "
        "factor compounds to exp(2 x Slope x shift) from 2026-11 + lag + 12; the Factor column shows the first step. "
        "Families not used keep factor 1.")
    fams = f["Product_Family"].astype(str).unique()
    tab = sens[sens["Product_Family"].isin(fams)].copy()
    tab["Used"] = tab["Product_Family"].isin(used.dropna(subset=["Slope"])["Product_Family"])
    tab["Factor"] = np.exp(tab["Slope"] * shift).where(tab["Used"], 1.0)
    by_fam = (adj.assign(Product_Family=adj["Product_Family"].astype(str))
              .groupby("Product_Family")[["Base_P50", "P50"]].sum()
              .rename(columns={"Base_P50": "Base P50", "P50": "Adjusted P50"}))
    tab = tab.merge(by_fam, left_on="Product_Family", right_index=True, how="left")
    tab["Change"] = tab["Adjusted P50"] - tab["Base P50"]
    st.dataframe(tab, hide_index=True, column_config={
        "Slope": st.column_config.NumberColumn(format="%.4f"), "Intercept": st.column_config.NumberColumn(format="%.4f"),
        "R2": st.column_config.NumberColumn(format="%.3f"), "Corr_EDA": st.column_config.NumberColumn(format="%.3f"),
        "Factor": st.column_config.NumberColumn(format="%.4f"),
        **{c: st.column_config.NumberColumn(format="localized") for c in ("Base P50", "Adjusted P50", "Change")}})


if __name__ == "__main__":
    render(cx.current())
