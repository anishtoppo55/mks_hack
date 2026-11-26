"""Data download: the filtered history, forecast, backtest and anomaly rows as CSV."""
import streamlit as st

from dashboard import analysis
from dashboard.views import filter_note, units

FORECAST_COLUMNS = ["Date", "SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel", "P10", "P50", "P90",
                    "Price", "Revenue_P50"]


def exports(ctx) -> dict:
    """Export name -> (description, source file, filtered frame)."""
    f = ctx.filtered(ctx.frame("forecast"))
    return {
        "history": ("Monthly history (cleaned)", "data/processed/clean_monthly.parquet",
                    ctx.filtered(ctx.frame("history"))),
        "forecast": ("Forecast P10 / P50 / P90 with P50 revenue at 2026 prices", "outputs/forecast_quantiles.csv",
                     f[[c for c in FORECAST_COLUMNS if c in f.columns]]),
        "backtest": ("Backtest and holdout predictions (y and f_<model>)",
                     "data/processed/backtest_predictions.parquet", ctx.filtered(ctx.frame("backtest"))),
        "anomalies": ("Anomaly register rows", "data/processed/anomaly_register.csv",
                      ctx.filtered(ctx.frame("anomalies"))),
    }


def render(ctx) -> None:
    st.title("Data download")
    filter_note(ctx)
    st.caption("Each file holds the rows that match the sidebar filters. The CSV is built when you click the button; "
               "dates are written as YYYY-MM.")
    items = exports(ctx)
    cols = st.columns(len(items))
    for col, (name, (label, source, frame)) in zip(cols, items.items()):
        col.metric(label, f"{units(len(frame))} rows")
        col.caption(f"Source: {source}")
        col.download_button(f"Download {name} (CSV)", (lambda fr=frame: analysis.csv_bytes(fr)),
                            file_name=f"{name}_filtered.csv", mime="text/csv", key=f"dl_{name}",
                            disabled=frame.empty)


if __name__ == "__main__":
    from dashboard.context import current

    render(current())
