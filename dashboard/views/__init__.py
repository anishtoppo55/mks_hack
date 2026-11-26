"""Dashboard views. Each module has render(ctx) and runs itself as a page script under st.navigation."""
import streamlit as st

from dashboard.data import covered_months, period_label

GRANULARITY = {"Monthly": "MS", "Quarterly": "QS", "Yearly": "YS"}


def units(v) -> str:
    """Whole units with thousands separators."""
    return "n/a" if v is None else f"{v:,.0f}"


def usd(v) -> str:
    """USD amount in millions."""
    return "n/a" if v is None else f"${v / 1e6:,.1f} M"


def pct(v, signed: bool = False) -> str:
    """Share or rate as a percent."""
    if v is None:
        return "n/a"
    return f"{v:+.1%}" if signed else f"{v:.1%}"


def granularity(key: str) -> str:
    """Granularity selector, returns the pandas frequency."""
    choice = st.segmented_control("Granularity", list(GRANULARITY), default="Monthly", key=key, required=True)
    return GRANULARITY[choice or "Monthly"]


def partial_note(tl, freq: str) -> None:
    """Caption naming the partial quarters or years of a timeline (open markers on the chart) and their months."""
    p = tl[tl["Partial"]]
    if p.empty:
        return
    items = "; ".join(f"{r.Part.lower()} {period_label(r.Date, freq)}: {covered_months(r)}" for r in p.itertuples())
    st.caption(f"Partial periods, drawn with open markers at the middle of the months they cover: {items}. "
               "Their totals cover only those months.")


def filter_note(ctx) -> None:
    """Caption with the active filters."""
    active = ctx.filters.by_column()
    text = "; ".join(f"{col}: {', '.join(map(str, vals))}" for col, vals in active.items()) if active else "none (all series)"
    st.caption(f"Filters: {text}")
    if ctx.filters.channels or ctx.filters.customers:
        st.caption("Channel and customer filters reach files without those columns (channel in the backtest rows; "
                   "stockouts, anomaly register and exception list) through the (SKU, region) series: a series that "
                   "changed channel or customer over time is kept whole there, while history and forecast are "
                   "filtered row by row.")
