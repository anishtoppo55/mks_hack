"""Procurement plan (prediction): P90 buy quantities with P50 and safety stock per SKU, monthly or quarterly."""
import plotly.express as px
import streamlit as st

from dashboard import analysis
from dashboard import data as d
from dashboard.views import filter_note, units

LEVELS = {"SKU": ("SKU_ID",), "SKU and region": ("SKU_ID", "Region")}
PERIODS = {"Monthly": "MS", "Quarterly": "QS"}


def render(ctx) -> None:
    st.title("Procurement plan from P90")
    filter_note(ctx)
    f = ctx.filtered(ctx.frame("forecast"))
    if f.empty:
        st.info("No forecast rows match the filters. Change or reset the filters in the sidebar.")
        return
    c1, c2 = st.columns(2)
    level = c1.segmented_control("Level", list(LEVELS), default="SKU", key="proc_level", required=True) or "SKU"
    period = c2.segmented_control("Period", list(PERIODS), default="Quarterly", key="proc_period",
                                  required=True) or "Quarterly"
    plan = analysis.procurement_plan(f, LEVELS[level], PERIODS[period])

    c = st.columns(4)
    c[0].metric("P90 to buy (19 months)", units(float(plan["P90"].sum())))
    c[1].metric("P50 (19 months)", units(float(plan["P50"].sum())))
    c[2].metric("Safety stock P90 - P50", units(float(plan["Safety_Stock"].sum())))
    c[3].metric("SKUs", units(plan["SKU_ID"].nunique()))
    st.caption("Source: outputs/forecast_quantiles.csv for the filters. Quantiles are summed over the series of each "
               "row, so P90 per SKU is the sum of its series P90 (a conservative buy quantity). Safety stock = P90 - "
               f"P50. Window {d.FORECAST_START:%Y-%m} to {d.FORECAST_END:%Y-%m}; 2026Q4 holds only 2026-11 and "
               "2026-12.")

    per = plan.groupby("Period")[["P50", "P90", "Safety_Stock"]].sum().reset_index()
    fig = px.bar(per, x="Period", y=["P50", "Safety_Stock"], title="P90 per period = P50 + safety stock",
                 labels={"value": "Units", "variable": ""})
    fig.update_layout(margin=dict(t=50, b=10), legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, key="proc_chart")

    st.subheader("Plan")
    wide = st.toggle("One column per period (P90)", value=False, key="proc_wide")
    if wide:
        keys = list(LEVELS[level])
        table = plan.pivot_table(index=keys, columns="Period", values="P90", aggfunc="sum").reset_index()
        table.columns.name = None
    else:
        table = plan
    st.dataframe(table, hide_index=True, column_config={
        c: st.column_config.NumberColumn(format="localized") for c in table.columns if c not in LEVELS[level]
        and c != "Period"})
    name = f"procurement_p90_{'sku_region' if len(LEVELS[level]) > 1 else 'sku'}_{period.lower()}.csv"
    st.download_button("Download procurement plan (CSV)", analysis.csv_bytes(table), file_name=name,
                       mime="text/csv", key="proc_download")


if __name__ == "__main__":
    from dashboard.context import current

    render(current())
