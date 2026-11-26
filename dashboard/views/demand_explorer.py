"""Demand explorer (training): drill-down, seasonality, zero months and lifecycle."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard import charts
from dashboard.views import filter_note, pct, units

FULL_YEARS = range(2019, 2026)
HEATMAP_SERIES = 40


def demand_chart(h: pd.DataFrame, title: str, lifecycle: pd.DataFrame = None) -> go.Figure:
    """Monthly Units_Demand (solid) vs Units_Sold (dashed), with launch and EOL markers when given."""
    m = h.groupby("Date", observed=True)[["Units_Demand", "Units_Sold"]].sum().reset_index()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=m["Date"], y=m["Units_Demand"], name="Units_Demand (unconstrained)",
                             line=dict(color=charts.HISTORY_COLOR)))
    fig.add_trace(go.Scatter(x=m["Date"], y=m["Units_Sold"], name="Units_Sold",
                             line=dict(color=charts.SOLD_COLOR, dash="dash")))
    if lifecycle is not None:
        for label, col, color in (("Launch", "Launch_Date", "#27ae60"), ("EOL", "EOL_Date", "#c0392b")):
            for when in lifecycle[col].dropna().unique():
                fig.add_shape(type="line", xref="x", yref="paper", x0=when, x1=when, y0=0, y1=1,
                              line=dict(color=color, dash="dot"))
                fig.add_annotation(x=when, y=1, xref="x", yref="paper", text=f"{label} {pd.Timestamp(when):%Y-%m}",
                                   showarrow=False, yanchor="bottom", font=dict(color=color))
    fig.update_layout(title=title, hovermode="x unified", yaxis_title="Units", margin=dict(t=60, b=10),
                      legend=dict(orientation="h", y=-0.2))
    return fig


def seasonal_index(h: pd.DataFrame) -> pd.DataFrame:
    """Month-of-year index of Units_Demand: each month over its year's monthly mean, averaged over 2019-2025."""
    m = h.groupby("Date", observed=True)["Units_Demand"].sum().reset_index()
    m = m[m["Date"].dt.year.isin(FULL_YEARS)]
    m["Year"], m["Month"] = m["Date"].dt.year, m["Date"].dt.month
    mean = m.groupby("Year")["Units_Demand"].transform("mean")
    m["Index"] = m["Units_Demand"] / mean.where(mean > 0)
    return m.groupby("Month", as_index=False)["Index"].mean()


def seasonality(ctx, h: pd.DataFrame) -> None:
    st.subheader("Seasonality")
    c1, c2 = st.columns(2)
    idx = seasonal_index(h)
    fig = px.bar(idx, x="Month", y="Index", title="Monthly index for the filtered set (1 = average month, 2019-2025)")
    fig.add_hline(y=1, line_dash="dot")
    fig.update_layout(xaxis=dict(tickmode="linear"), margin=dict(t=50, b=10))
    c1.plotly_chart(fig, key="explorer_season")
    if ctx.filters.families:
        si = ctx.table("seasonal_index_family_region")
        si = si[si["Product_Family"].isin(ctx.filters.families)]
        if ctx.filters.regions:
            si = si[si["Region"].isin(ctx.filters.regions)]
        title = "EDA index by family and region (reports/eda/seasonal_index_family_region.csv)"
        color = si["Product_Family"] + " / " + si["Region"]
    else:
        si = ctx.table("seasonal_index_region")
        if ctx.filters.regions:
            si = si[si["Region"].isin(ctx.filters.regions)]
        title = "EDA index by region (reports/eda/seasonal_index_region.csv); select a family for family x region"
        color = si["Region"]
    if si.empty:
        c2.info("No EDA seasonal index rows for the filters.")
    else:
        fig = px.line(si.assign(Series=color), x="Month", y="Index", color="Series", markers=True, title=title)
        fig.update_layout(xaxis=dict(tickmode="linear"), legend_title_text="", margin=dict(t=50, b=10))
        c2.plotly_chart(fig, key="explorer_season_eda")


def zero_months(ctx, h: pd.DataFrame) -> None:
    st.subheader("Zero months and intermittency")
    sp = ctx.filtered(ctx.frame("series_profile"))
    if sp.empty:
        st.info("No series profile rows match the filters.")
        return
    c = st.columns(3)
    c[0].metric("Series", units(len(sp)))
    c[1].metric("Median share of zero months", pct(float(sp["zero_share"].median())))
    c[2].metric("Series with over half zero months", units(int((sp["zero_share"] > 0.5).sum())))
    c1, c2 = st.columns(2)
    fig = px.histogram(sp, x="zero_share", nbins=20, title="Share of zero months per series (series_profile)")
    fig.update_layout(xaxis_tickformat=".0%", margin=dict(t=50, b=10))
    c1.plotly_chart(fig, key="explorer_zero_hist")
    sb = sp["SB_Class"].astype(str).value_counts().rename_axis("SB_Class").rename("Series").reset_index()
    c2.plotly_chart(charts.bar(sb, "SB_Class", "Series", title="Syntetos-Boylan class"), key="explorer_sb")

    top = (h.groupby(["SKU_ID", "Region"], observed=True)["Units_Demand"].sum()
           .sort_values(ascending=False).head(HEATMAP_SERIES).index)
    if len(top):
        pairs = pd.MultiIndex.from_arrays([h["SKU_ID"].astype(str), h["Region"].astype(str)])
        sub = h[pairs.isin([(str(s), str(r)) for s, r in top])].copy()
        sub["Series"] = sub["SKU_ID"].astype(str) + " | " + sub["Region"].astype(str)
        grid = sub.pivot_table(index="Series", columns="Date", values="Units_Demand", aggfunc="sum", observed=True)
        zero = (grid == 0).astype(float).where(grid.notna())
        fig = px.imshow(zero, color_continuous_scale=[[0, "#dfe9f3"], [1, "#c0392b"]], aspect="auto",
                        title=f"Zero months (red) for the top {len(top)} series by demand; blank = no row")
        fig.update_layout(coloraxis_showscale=False, margin=dict(t=50, b=10), height=max(300, 16 * len(top)))
        st.plotly_chart(fig, key="explorer_zero_heat")


def lifecycle(ctx) -> pd.DataFrame:
    st.subheader("Lifecycle")
    sm = ctx.filtered(ctx.frame("sku_master"))
    if sm.empty:
        st.info("No SKU master rows match the filters.")
        return sm
    status = sm["Lifecycle_Status"].fillna("missing").value_counts().rename_axis("Lifecycle_Status").rename("SKUs")
    c1, c2 = st.columns([1, 2])
    c1.dataframe(status.reset_index(), hide_index=True)
    c2.dataframe(sm[["SKU_ID", "Product_Family", "SKU_Description", "Lifecycle_Status", "Launch_Date", "EOL_Date",
                     "Replaces_SKU"]], hide_index=True)
    return sm


def render(ctx) -> None:
    st.title("Demand explorer")
    filter_note(ctx)
    h = ctx.filtered(ctx.frame("history"))
    if h.empty:
        st.info("No history rows match the filters (for example a cold-start SKU with forecast only). "
                "Change or reset the filters in the sidebar.")
        lifecycle(ctx)
        return

    st.plotly_chart(demand_chart(h, "Monthly demand vs sales for the filtered set"), key="explorer_total")
    c1, c2 = st.columns(2)
    for col, dim, title in ((c1, "Customer_Name", "Top customers"), (c2, "Product_Family", "Families")):
        g = (h.groupby(dim, observed=True)["Units_Demand"].sum().sort_values(ascending=False).head(15)
             .rename("Units_Demand").reset_index())
        col.plotly_chart(charts.bar(g, "Units_Demand", dim, title=f"{title} by demand 2019-2026", orientation="h"),
                         key=f"explorer_{dim}")

    st.subheader("One series")
    totals = h.groupby(["SKU_ID", "Region"], observed=True)["Units_Demand"].sum().sort_values(ascending=False)
    labels = [f"{s} | {r}" for s, r in totals.index]
    choice = st.selectbox("Series (SKU | Region), sorted by demand", labels, key="explorer_series")
    sku, region = choice.split(" | ", 1)
    one = h[(h["SKU_ID"] == sku) & (h["Region"] == region)]
    sm = ctx.frame("sku_master")
    life = sm[sm["SKU_ID"] == sku]
    st.plotly_chart(demand_chart(one, f"{choice}", life), key="explorer_one")
    sp = ctx.frame("series_profile")
    prof = sp[(sp["SKU_ID"] == sku) & (sp["Region"] == region)]
    if len(prof):
        p = prof.iloc[0]
        c = st.columns(6)
        c[0].metric("SB class", str(p["SB_Class"]))
        c[1].metric("Zero months", pct(float(p["zero_share"])))
        c[2].metric("Customer", str(p["Customer_Name"]))
        c[3].metric("First / last", f"{p['First_Date']:%Y-%m} / {p['Last_Date']:%Y-%m}")
        c[4].metric("Launch / EOL", " / ".join("n/a" if pd.isna(v) else f"{v:%Y-%m}"
                                               for v in (p["Launch_Date"], p["EOL_Date"])))
        c[5].metric("Replaces", "n/a" if pd.isna(p["Replaces_SKU"]) else str(p["Replaces_SKU"]))

    seasonality(ctx, h)
    zero_months(ctx, h)
    lifecycle(ctx)


if __name__ == "__main__":
    from dashboard.context import current

    render(current())
