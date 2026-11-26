"""Lifecycle (training + prediction): launch to EOL per SKU, EOL inside the forecast window and planned launches."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard import charts
from dashboard import data as d
from dashboard.views import filter_note, units

GANTT_START = pd.Timestamp("2019-01-01")
STATUS_COLORS = {"Active": "#6c8ebf", "EOL Announced": "#c0392b", "Discontinued": "#7f8c8d",
                 "Planned Launch": "#27ae60"}


def gantt(sm: pd.DataFrame) -> go.Figure:
    """Launch_Date to EOL_Date per SKU (open-ended SKUs run to 2028-05); bars start at 2019-01 at the earliest."""
    g = sm.copy()
    g["Start"] = g["Launch_Date"].fillna(GANTT_START).clip(lower=GANTT_START)
    g["End"] = (g["EOL_Date"].fillna(d.FORECAST_END) + pd.offsets.MonthEnd(0)).clip(upper=d.FORECAST_END
                                                                                     + pd.offsets.MonthEnd(0))
    g["Label"] = g["SKU_ID"] + g["Replaces_SKU"].map(lambda v: "" if pd.isna(v) else f" (replaces {v})")
    fig = px.timeline(g, x_start="Start", x_end="End", y="Label", color="Lifecycle_Status",
                      color_discrete_map=STATUS_COLORS, hover_data=["Launch_Date", "EOL_Date", "Product_Family"])
    fig.update_yaxes(autorange="reversed", title="")
    fig.update_layout(height=max(300, 22 * len(g) + 120), margin=dict(t=50, b=10), legend_title_text="",
                      legend=dict(orientation="h", y=-0.1))
    return charts.mark_forecast(fig)


def eol_table(sm: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """SKUs with EOL in the forecast window: forecast P50 up to and after the EOL month."""
    eol = sm[sm["EOL_Date"].between(d.FORECAST_START, d.FORECAST_END)][["SKU_ID", "Product_Family", "EOL_Date",
                                                                         "Lifecycle_Status"]]
    rows = []
    for r in eol.itertuples():
        fs = f[f["SKU_ID"].astype(str) == r.SKU_ID]
        rows.append({"SKU_ID": r.SKU_ID, "Product_Family": r.Product_Family, "EOL_Date": r.EOL_Date,
                     "Lifecycle_Status": r.Lifecycle_Status, "Series": fs["Region"].nunique(),
                     "P50 up to EOL": float(fs.loc[fs["Date"] <= r.EOL_Date, "P50"].sum()),
                     "P50 after EOL": float(fs.loc[fs["Date"] > r.EOL_Date, "P50"].sum())})
    return pd.DataFrame(rows, columns=["SKU_ID", "Product_Family", "EOL_Date", "Lifecycle_Status", "Series",
                                       "P50 up to EOL", "P50 after EOL"])


def handover(row, f: pd.DataFrame, h: pd.DataFrame) -> go.Figure:
    """Predecessor history and forecast with the successor forecast, launch and predecessor EOL marked."""
    fig = go.Figure()
    pred, succ = row["predecessor"], row["successor"]
    ph = h[(h["SKU_ID"].astype(str) == pred) & (h["Date"] >= d.HISTORY_END - pd.DateOffset(months=23))]
    ph = ph.groupby("Date", observed=True)["Units_Demand"].sum().reset_index()
    fig.add_trace(go.Scatter(x=ph["Date"], y=ph["Units_Demand"], name=f"{pred} Units_Demand (history)",
                             line=dict(color=charts.HISTORY_COLOR)))
    months = pd.DataFrame({"Date": pd.date_range(d.FORECAST_START, d.FORECAST_END, freq="MS")})
    total = months.copy()
    total["P50"] = 0.0
    for sku, color, name in ((pred, charts.FORECAST_COLOR, "predecessor taper"), (succ, "#27ae60", "successor ramp")):
        s = f[f["SKU_ID"].astype(str) == sku].groupby("Date")["P50"].sum().reset_index()
        s = months.merge(s, on="Date", how="left").fillna(0.0)
        total["P50"] += s["P50"]
        fig.add_trace(go.Scatter(x=s["Date"], y=s["P50"], name=f"{sku} P50 ({name})", line=dict(color=color)))
    fig.add_trace(go.Scatter(x=total["Date"], y=total["P50"], name="Successor + predecessor P50",
                             line=dict(color="#555555", dash="dot")))
    for when, label, color in ((row["launch"], f"{succ} launch", "#27ae60"),
                               (row["pred_EOL"], f"{pred} EOL", "#c0392b")):
        fig.add_shape(type="line", xref="x", yref="paper", x0=when, x1=when, y0=0, y1=0.9,
                      line=dict(color=color, dash="dash"))
        fig.add_annotation(x=when, y=0.9, xref="x", yref="paper", text=f"{label} {when:%Y-%m}", showarrow=False,
                           yanchor="bottom", font=dict(color=color))
    fig.update_layout(title=f"{pred} to {succ}", hovermode="x unified", yaxis_title="Units",
                      margin=dict(t=60, b=10), legend=dict(orientation="h", y=-0.25))
    return charts.mark_forecast(fig)


def render(ctx) -> None:
    st.title("Lifecycle: EOL and launches")
    filter_note(ctx)
    sm = ctx.filtered(ctx.frame("sku_master"))
    if sm.empty:
        st.info("No SKU master rows match the filters. Change or reset the filters in the sidebar.")
        return
    f = ctx.filtered(ctx.frame("forecast"))
    events = sm[sm["EOL_Date"].notna() | sm["Replaces_SKU"].notna()
                | (sm["Launch_Date"] >= d.HISTORY_END - pd.DateOffset(years=3))
                | (sm["Lifecycle_Status"] != "Active")]
    c = st.columns(4)
    c[0].metric("SKUs in the filter", units(len(sm)))
    c[1].metric("EOL inside the forecast window", units(int(sm["EOL_Date"].between(d.FORECAST_START,
                                                                                  d.FORECAST_END).sum())))
    c[2].metric("Planned launches", units(int((sm["Lifecycle_Status"] == "Planned Launch").sum())))
    c[3].metric("SKUs with a lifecycle event", units(len(events)))

    st.subheader("Launch to EOL per SKU")
    show_all = st.toggle("Show every SKU in the filter (default: SKUs with an EOL, a predecessor, a launch since "
                         f"{d.HISTORY_END - pd.DateOffset(years=3):%Y-%m} or a status other than Active)",
                         value=False, key="life_all")
    shown = sm if show_all else events
    if shown.empty:
        st.info("No lifecycle events for the filtered SKUs; switch on 'Show every SKU'.")
    else:
        st.plotly_chart(gantt(shown.sort_values(["Product_Family", "Launch_Date"])), key="life_gantt")
    st.caption("Source: data/processed/sku_master_clean.parquet. Bars without an EOL run to the end of the forecast.")

    st.subheader("EOL inside the forecast window")
    et = eol_table(sm, f)
    if et.empty:
        st.info("No filtered SKU reaches EOL between 2026-11 and 2028-05.")
    else:
        st.dataframe(et, hide_index=True, column_config={c: st.column_config.NumberColumn(format="localized")
                                                         for c in ("P50 up to EOL", "P50 after EOL")})
        st.caption("The forecast is forced to 0 after the EOL month; 'P50 after EOL' reads it from "
                   "outputs/forecast_quantiles.csv.")

    st.subheader("Planned launches (cold start)")
    cs = ctx.frame("cold_start")
    allowed = set(sm["SKU_ID"].astype(str))
    cs = cs[cs["successor"].isin(allowed) | cs["predecessor"].isin(allowed)]
    if cs.empty:
        st.info("No planned launch replaces or is a filtered SKU.")
        return
    st.dataframe(cs, hide_index=True)
    st.caption("Source: data/processed/cold_start_base.csv (base level, ramp factors by months since launch).")
    succ = st.selectbox("Successor", cs["successor"].tolist(), key="life_successor")
    row = cs[cs["successor"] == succ].iloc[0]
    full_f, full_h = ctx.frame("forecast"), ctx.frame("history")
    if ctx.filters.regions:
        full_f = full_f[full_f["Region"].isin(ctx.filters.regions)]
        full_h = full_h[full_h["Region"].isin(ctx.filters.regions)]
    st.plotly_chart(handover(row, full_f, full_h), key="life_handover")
    st.caption("Both SKUs are drawn even when only one is in the SKU filter; a region filter applies to both.")


if __name__ == "__main__":
    from dashboard.context import current

    render(current())
