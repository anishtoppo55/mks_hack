"""Planner exception list (prediction): forecast series that need review, each with reason codes."""
import pandas as pd
import streamlit as st

from dashboard import analysis, charts
from dashboard import context as cx
from dashboard.views import filter_note, units

TH = analysis.DEFAULT_THRESHOLDS


def thresholds() -> dict:
    """In-page threshold controls."""
    with st.expander("Thresholds", expanded=False):
        c = st.columns(3)
        out = {
            "change": c[0].slider("Change P50 next 12 vs last 12 months (+/-)", 0.1, 2.0, float(TH["change"]), 0.05,
                                  key="exc_change"),
            "band": c[1].slider("Band (P90 - P10) / P50 above", 0.5, 3.0, float(TH["band"]), 0.05, key="exc_band"),
            "dormant_months": c[2].slider("Dormant: months since last order at least", 1, 24,
                                          int(TH["dormant_months"]), key="exc_dormant"),
            "wape": c[0].slider("Holdout WAPE above", 0.1, 3.0, float(TH["wape"]), 0.05, key="exc_wape"),
            "wape_min_actual": c[1].number_input("Holdout WAPE only with actual units at least", 0, 10_000,
                                                 int(TH["wape_min_actual"]), 10, key="exc_wape_min"),
            "anomalies": c[2].slider("Anomaly register rows at least", 1, 100, int(TH["anomalies"]),
                                     key="exc_anomalies"),
        }
    return out


def render(ctx) -> None:
    st.title("Planner exception list")
    filter_note(ctx)
    th = thresholds()
    ex = cx.exceptions(ctx.root, tuple(sorted(th.items())))
    ex = ctx.filtered(ex)
    series = ctx.filtered(ctx.frame("forecast"))[["SKU_ID", "Region"]].drop_duplicates()
    if series.empty:
        st.info("No forecast series match the filters. Change or reset the filters in the sidebar.")
        return
    codes = list(analysis.REASONS)
    counts = {c: int(ex["Reasons"].str.contains(rf"\b{c}\b").sum()) for c in codes}
    c = st.columns(3)
    c[0].metric("Series to review", units(len(ex)))
    c[1].metric("Forecast series in the filter", units(len(series)))
    c[2].metric("P50 of the flagged series (19 months)", units(float(ex["P50_19m"].sum())))

    reasons = pd.DataFrame({"Reason": codes, "Series": [counts[k] for k in codes],
                            "Rule": [analysis.REASONS[k] for k in codes]})
    c1, c2 = st.columns([1, 2])
    c1.plotly_chart(charts.bar(reasons, "Series", "Reason", title="Series per reason", orientation="h"),
                    key="exc_reason_chart")
    c2.dataframe(reasons, hide_index=True)
    pick = st.multiselect("Show series with any of these reasons", codes, default=[], placeholder="All reasons",
                          key="exc_reasons")
    shown = ex[ex["Reasons"].map(lambda r: any(p in r.split(", ") for p in pick))] if pick else ex
    if shown.empty:
        st.info("No series need review for the filters and thresholds.")
        return
    st.caption("Sources: outputs/forecast_quantiles.csv, clean_monthly.parquet (last 12 months 2025-11 to 2026-10), "
               "series_profile.parquet, sku_master_clean.parquet, backtest_predictions.parquet (fold 2025-03, "
               "f_final_round vs y) and anomaly_register.csv.")
    st.dataframe(shown, hide_index=True, column_config={
        "Change": st.column_config.NumberColumn(format="percent"),
        "Band": st.column_config.NumberColumn(format="%.2f"),
        "Holdout_WAPE": st.column_config.NumberColumn(format="percent"),
        "EOL_Date": st.column_config.DateColumn(format="YYYY-MM"),
        **{c: st.column_config.NumberColumn(format="localized") for c in ("Hist_12m", "P50_12m", "P50_19m",
                                                                          "Holdout_Actual")}})
    st.download_button("Download exception list (CSV)", analysis.csv_bytes(shown), file_name="planner_exceptions.csv",
                       mime="text/csv", key="exc_download")


if __name__ == "__main__":
    render(cx.current())
