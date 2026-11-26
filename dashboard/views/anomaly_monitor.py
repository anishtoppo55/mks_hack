"""Anomaly monitor (training): flagged points on a series with type, reason and action."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import charts
from dashboard.views import filter_note, units

FLAGS = {
    "Is_Stockout": ("Stockout", "triangle-down"),
    "Possible_Constraint": ("Possible supply constraint", "triangle-up"),
    "Is_One_Off_Order": ("One-off order", "star"),
    "Is_COVID": ("COVID period", "square-open"),
    "Is_ERP_Migration": ("ERP migration", "x"),
}
HOVER = ["Issue", "Column", "Old_Value", "New_Value", "Action"]


def series_figure(one: pd.DataFrame, flags: pd.DataFrame, reg: pd.DataFrame, title: str) -> go.Figure:
    """Units_Demand and Units_Sold with register markers by Category and clean_monthly flag markers."""
    m = one.sort_values("Date")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=m["Date"], y=m["Units_Demand"], name="Units_Demand", line=dict(color=charts.HISTORY_COLOR)))
    fig.add_trace(go.Scatter(x=m["Date"], y=m["Units_Sold"], name="Units_Sold",
                             line=dict(color=charts.SOLD_COLOR, dash="dash")))
    level = m.set_index("Date")["Units_Demand"]
    level = level.groupby(level.index).sum()
    top = float(level.max()) if len(level) and level.notna().any() else 1.0

    pts = reg.dropna(subset=["Date"]).copy()
    if len(pts):
        pts["y"] = pts["Date"].map(level).fillna(0.0)
        for cat, g in pts.groupby("Category", observed=True):
            text = g[HOVER].astype(str).apply(
                lambda r: "<br>".join(f"{c}: {r[c]}" for c in HOVER), axis=1)
            fig.add_trace(go.Scatter(
                x=g["Date"], y=g["y"], mode="markers", name=f"Register: {cat}",
                marker=dict(color=charts.CATEGORY_COLORS.get(str(cat), "#333"), size=10, symbol="circle-open",
                            line=dict(width=2)),
                text=text, hovertemplate="%{x|%Y-%m}<br>%{text}<extra>" + str(cat) + "</extra>"))

    fl = flags.sort_values("Date")
    for i, (col, (label, symbol)) in enumerate(FLAGS.items()):
        if col not in fl:
            continue
        hit = fl[fl[col].fillna(False).astype(bool)]
        if hit.empty:
            continue
        fig.add_trace(go.Scatter(x=hit["Date"], y=[-(0.04 + 0.035 * i) * top] * len(hit), mode="markers",
                                 name=f"Flag: {label}", marker=dict(symbol=symbol, size=8),
                                 hovertemplate=f"%{{x|%Y-%m}} {label}<extra></extra>"))
    fig.update_layout(title=title, hovermode="closest", yaxis_title="Units", margin=dict(t=60, b=10),
                      legend=dict(orientation="h", y=-0.2))
    return fig


def render(ctx) -> None:
    st.title("Anomaly monitor")
    filter_note(ctx)
    reg = ctx.filtered(ctx.frame("anomalies"))
    if reg.empty:
        st.info("No anomaly register rows match the filters. Change or reset the filters in the sidebar.")
        return

    counts = (reg.dropna(subset=["SKU_ID", "Region"])
              .groupby(["SKU_ID", "Region"], observed=True).size().sort_values(ascending=False))
    counts = counts[counts > 0]
    h = ctx.filtered(ctx.frame("history"))
    have = set(zip(h["SKU_ID"].astype(str), h["Region"].astype(str)))
    labels = [f"{s} | {r} ({n:,} rows)" for (s, r), n in counts.items() if (str(s), str(r)) in have]
    if not labels:
        st.info("No series with register rows and history match the filters.")
    else:
        choice = st.selectbox("Series (default: most register rows within the filters)", labels, key="anomaly_series")
        sku, region = choice.rsplit(" (", 1)[0].split(" | ", 1)
        one = h[(h["SKU_ID"] == sku) & (h["Region"] == region)]
        fl = ctx.frame("history_flags")
        fl = fl[(fl["SKU_ID"] == sku) & (fl["Region"] == region)]
        flags = one[["Date", "Is_Stockout", "Possible_Constraint", "Is_COVID"]].merge(
            fl[["Date", "Is_One_Off_Order", "Is_ERP_Migration"]], on="Date", how="left")
        rows = reg[(reg["SKU_ID"] == sku) & ((reg["Region"] == region) | reg["Region"].isna())]
        st.plotly_chart(series_figure(one, flags, rows, f"{sku} | {region}: register rows and flags"),
                        key="anomaly_chart")
        st.caption("Circles: anomaly register rows at the month's Units_Demand, colored by Category (hover for issue, "
                   "column, old and new value, action). Symbols below zero: clean_monthly flags.")
        c = st.columns(len(FLAGS))
        for col, (flag, (label, _)) in zip(c, FLAGS.items()):
            col.metric(label, units(int(flags[flag].fillna(False).astype(bool).sum())))

    st.subheader("Register rows within the filters")
    c1, c2, c3 = st.columns(3)
    issue = c1.multiselect("Issue type", sorted(reg["Issue"].dropna().astype(str).unique()), key="anomaly_issue",
                           placeholder="All")
    cat = c2.multiselect("Category", sorted(reg["Category"].dropna().astype(str).unique()), key="anomaly_category",
                         placeholder="All")
    action = c3.multiselect("Action", sorted(reg["Action"].dropna().astype(str).unique()), key="anomaly_action",
                            placeholder="All")
    t = reg
    for col, sel in (("Issue", issue), ("Category", cat), ("Action", action)):
        if sel:
            t = t[t[col].astype(str).isin(sel)]
    per_issue = (t.groupby(["Issue_ID", "Issue", "Category"], observed=True).size().rename("Rows")
                 .reset_index().sort_values("Rows", ascending=False))
    st.markdown(f"**{len(t):,} rows, counts per issue**")
    st.dataframe(per_issue, hide_index=True)
    st.dataframe(t.sort_values(["Date", "SKU_ID"]).head(5000), hide_index=True)
    if len(t) > 5000:
        st.caption(f"Showing the first 5,000 of {len(t):,} rows.")


if __name__ == "__main__":
    from dashboard.context import current

    render(current())
