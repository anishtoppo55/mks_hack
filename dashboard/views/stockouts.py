"""Stockouts and lost sales (training): requested vs shipped vs lost, lost units by family, region and reason."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard import charts
from dashboard.views import filter_note, pct, units

TOP_SERIES = 20


def monthly_figure(so: pd.DataFrame) -> go.Figure:
    m = so.groupby("Date")[["Requested_Units", "Shipped_Units", "Backordered_Units", "Lost_Units"]].sum().reset_index()
    fig = go.Figure()
    for col, color, dash in (("Requested_Units", charts.HISTORY_COLOR, None), ("Shipped_Units", charts.SOLD_COLOR,
                             "dash"), ("Backordered_Units", "#d9822b", None), ("Lost_Units", "#c0392b", None)):
        fig.add_trace(go.Scatter(x=m["Date"], y=m[col], name=col, line=dict(color=color, dash=dash)))
    fig.update_layout(title="Stockout records per month: requested vs shipped vs backordered vs lost",
                      hovermode="x unified", yaxis_title="Units", margin=dict(t=60, b=10),
                      legend=dict(orientation="h", y=-0.2))
    return fig


def gap_figure(h: pd.DataFrame) -> go.Figure:
    """Units_Demand - Units_Sold per month with the share of rows flagged Is_Stockout."""
    m = h.groupby("Date", observed=True).agg(Demand=("Units_Demand", "sum"), Sold=("Units_Sold", "sum"),
                                             Stockout_Rows=("Is_Stockout", "sum")).reset_index()
    m["Gap"] = m["Demand"] - m["Sold"]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=m["Date"], y=m["Gap"], name="Units_Demand - Units_Sold", marker_color="#c0392b"))
    fig.add_trace(go.Scatter(x=m["Date"], y=m["Stockout_Rows"], name="Rows flagged Is_Stockout", yaxis="y2",
                             line=dict(color=charts.HISTORY_COLOR)))
    fig.update_layout(title="Demand not served: Units_Demand - Units_Sold (clean_monthly)", hovermode="x unified",
                      yaxis=dict(title="Units"), yaxis2=dict(title="Rows", overlaying="y", side="right"),
                      margin=dict(t=60, b=10), legend=dict(orientation="h", y=-0.2))
    return fig


def render(ctx) -> None:
    st.title("Stockouts and lost sales")
    filter_note(ctx)
    so = ctx.filtered(ctx.frame("stockouts")).copy()
    h = ctx.filtered(ctx.frame("history"))
    if so.empty and h.empty:
        st.info("No stockout or history rows match the filters. Change or reset the filters in the sidebar.")
        return
    if not so.empty:
        fam = ctx.frame("sku_master").set_index("SKU_ID")["Product_Family"]
        so["Product_Family"] = so["SKU_ID"].astype(str).map(fam)
        req, shp, lost = (float(so[c].sum()) for c in ("Requested_Units", "Shipped_Units", "Lost_Units"))
        c = st.columns(5)
        c[0].metric("Stockout records", units(len(so)))
        c[1].metric("Requested units", units(req))
        c[2].metric("Shipped units", units(shp))
        c[3].metric("Lost units", units(lost))
        c[4].metric("Fill rate (shipped / requested)", pct(shp / req if req else None))
        st.caption(f"Source: data/processed/stockouts_clean.parquet, {so['Date'].min():%Y-%m} to "
                   f"{so['Date'].max():%Y-%m}. Lost units are demand that was neither shipped nor backordered.")
        st.plotly_chart(monthly_figure(so), key="so_monthly")

        st.subheader("Lost units by family, region and reason")
        cols = st.columns(3)
        for col, dim in zip(cols, ("Product_Family", "Region", "Reason")):
            g = (so.groupby(dim, observed=True)["Lost_Units"].sum().sort_values(ascending=False)
                 .rename("Lost_Units").reset_index())
            g[dim] = g[dim].astype(str)
            col.plotly_chart(charts.bar(g, "Lost_Units", dim, title=f"by {dim}", orientation="h"),
                             key=f"so_by_{dim}")
        reason = (so.groupby(["Reason"], observed=True)
                  .agg(Records=("Lost_Units", "size"), Lost_Units=("Lost_Units", "sum"),
                       Stockout_Days=("Stockout_Days", "mean"))
                  .sort_values("Lost_Units", ascending=False).reset_index())
        st.dataframe(reason, hide_index=True, column_config={
            "Stockout_Days": st.column_config.NumberColumn("Mean stockout days", format="%.1f")})

        st.subheader(f"Top {TOP_SERIES} series by lost units")
        top = (so.groupby(["SKU_ID", "Region"], observed=True)
               .agg(Product_Family=("Product_Family", "first"), Records=("Lost_Units", "size"),
                    Requested_Units=("Requested_Units", "sum"), Shipped_Units=("Shipped_Units", "sum"),
                    Lost_Units=("Lost_Units", "sum"), Stockout_Days=("Stockout_Days", "sum"))
               .sort_values("Lost_Units", ascending=False).head(TOP_SERIES).reset_index())
        top["Fill_Rate"] = top["Shipped_Units"] / top["Requested_Units"].where(top["Requested_Units"] > 0)
        st.dataframe(top, hide_index=True, column_config={"Fill_Rate": st.column_config.NumberColumn(format="percent")})
    else:
        st.info("No stockout records match the filters.")

    st.subheader("Demand vs sales gap")
    if h.empty:
        st.info("No history rows match the filters.")
        return
    st.plotly_chart(gap_figure(h), key="so_gap")
    gap = h["Units_Demand"].sum() - h["Units_Sold"].sum()
    st.caption(f"Total gap 2019-01 to 2026-10: {units(float(gap))} units. Units_Demand is the unconstrained target "
               "the forecast predicts; Units_Sold is the recorded sales.")


if __name__ == "__main__":
    from dashboard.context import current

    render(current())
