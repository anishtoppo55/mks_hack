"""Forecast & accuracy (prediction): forecast vs history, backtest WAPE and bias by family, region and horizon."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard import charts
from dashboard import data as d
from dashboard.views import filter_note, granularity, partial_note, pct, units

BACKTEST_FOLDS = ["2023-03", "2023-09", "2024-03"]
FOLDS = {
    "pooled_backtest": ("Pooled backtest (2023-03, 2023-09, 2024-03)", BACKTEST_FOLDS),
    "2025-03": ("Holdout 2025-03", ["2025-03"]),
    "2023-03": ("Fold 2023-03", ["2023-03"]),
    "2023-09": ("Fold 2023-09", ["2023-09"]),
    "2024-03": ("Fold 2024-03", ["2024-03"]),
    "pooled_all": ("Pooled backtest + holdout", BACKTEST_FOLDS + ["2025-03"]),
}
LEVELS = {"Product_Family": "Product family", "Region": "Region", "h": "Horizon (months ahead)",
          "h_bucket": "Horizon bucket"}
BASELINE = "snaive"


def recompute(bt: pd.DataFrame, models: list, folds: list) -> pd.DataFrame:
    """WAPE = sum|y - f| / sum y and bias = (sum f - sum y) / sum y per level and group from backtest rows."""
    b = bt[bt["fold"].astype(str).isin(folds)]
    out = []
    for level in ["overall"] + list(LEVELS):
        keys = b[level].astype(str) if level != "overall" else pd.Series("all", index=b.index)
        y = b["y"].astype("float64")
        for model in models:
            f = b[f"f_{model}"].astype("float64")
            g = pd.DataFrame({"group": keys, "y": y, "f": f, "e": (y - f).abs()}).groupby("group", observed=True)
            s = g.sum()
            s["rows"] = g.size()
            res = pd.DataFrame({
                "model": model, "level": level, "group": s.index,
                "WAPE": s["e"] / s["y"].replace(0, np.nan), "bias": (s["f"] - s["y"]) / s["y"].replace(0, np.nan),
                "actual": s["y"], "forecast": s["f"], "rows": s["rows"],
            })
            out.append(res)
    return pd.concat(out, ignore_index=True)


def accuracy(ctx) -> None:
    st.subheader("Backtest accuracy: WAPE and bias")
    met = ctx.frame("metrics")
    models = list(dict.fromkeys(met["model"]))
    c1, c2, c3 = st.columns(3)
    model = c1.selectbox("Model", models, index=models.index("final_round") if "final_round" in models else 0,
                         key="acc_model")
    fold_ids = [f for f in FOLDS if f in set(met["fold"].astype(str))]
    fold = c2.selectbox("Fold", fold_ids, format_func=lambda f: FOLDS[f][0], key="acc_fold")
    compare = c3.checkbox(f"Compare with seasonal naive ({BASELINE})", value=True, key="acc_compare")
    shown = [model] + ([BASELINE] if compare and model != BASELINE else [])

    if ctx.filters.is_empty():
        m = met[(met["fold"].astype(str) == fold) & met["model"].isin(shown)].copy()
        source = "reports/modeling/backtest_metrics.csv"
    else:
        bt = ctx.filtered(ctx.frame("backtest"))
        if bt.empty:
            st.info("No backtest rows match the filters.")
            return
        cols = [f"f_{x}" for x in shown]
        missing = [c for c in cols if c not in bt]
        if missing:
            st.info(f"Backtest predictions lack {', '.join(missing)}; cannot recompute for the filters.")
            return
        m = recompute(bt, shown, FOLDS[fold][1])
        source = ("recomputed from data/processed/backtest_predictions.parquet for the filtered rows "
                  "(f_<model> vs y), because filters are active")
    if m.empty:
        st.info(f"No metrics for model {model} and fold {fold}.")
        return
    m["group"] = m["group"].astype(str)
    st.caption(f"Source: {source}. WAPE = sum|actual - forecast| / sum actual; bias = (sum forecast - sum actual) / "
               "sum actual.")

    overall = m[m["level"] == "overall"].set_index("model")
    c = st.columns(4)
    if model in overall.index:
        c[0].metric(f"WAPE {model}", pct(float(overall.loc[model, "WAPE"])))
        c[1].metric(f"Bias {model}", pct(float(overall.loc[model, "bias"]), signed=True))
    if BASELINE in overall.index and model != BASELINE:
        c[2].metric(f"WAPE {BASELINE}", pct(float(overall.loc[BASELINE, "WAPE"])))
    if model in overall.index:
        c[3].metric("Scored rows", units(float(overall.loc[model, "rows"])))

    for level, label in LEVELS.items():
        sub = m[m["level"] == level].copy()
        if sub.empty:
            continue
        if level == "h":
            sub["order"] = pd.to_numeric(sub["group"], errors="coerce")
        elif level == "h_bucket":
            sub["order"] = sub["group"].map({"1-3": 1, "4-6": 2, "7-12": 3, "13-19": 4})
        else:
            sub["order"] = sub["group"]
        sub = sub.sort_values("order")
        cw, cb = st.columns(2)
        if level == "h":
            fw = px.line(sub, x="order", y="WAPE", color="model", markers=True, title=f"WAPE by {label.lower()}")
            fb = px.line(sub, x="order", y="bias", color="model", markers=True, title=f"Bias by {label.lower()}")
            for fig in (fw, fb):
                fig.update_layout(xaxis_title="h", xaxis=dict(tickmode="linear"))
        else:
            fw = px.bar(sub, x="group", y="WAPE", color="model", barmode="group", title=f"WAPE by {label.lower()}")
            fb = px.bar(sub, x="group", y="bias", color="model", barmode="group", title=f"Bias by {label.lower()}")
        fw.update_layout(yaxis_tickformat=".0%", margin=dict(t=50, b=10), xaxis_title="")
        fb.update_layout(yaxis_tickformat=".0%", margin=dict(t=50, b=10), xaxis_title="")
        fb.add_hline(y=0, line_dash="dot")
        cw.plotly_chart(fw, key=f"acc_wape_{level}")
        cb.plotly_chart(fb, key=f"acc_bias_{level}")
    with st.expander("Metric table"):
        st.dataframe(m.drop(columns=[c for c in ("fold",) if c in m]), hide_index=True)


def forecast_table(f: pd.DataFrame) -> None:
    st.subheader("Forecast rows for the filters")
    per = (f.groupby(["SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel"], observed=True)
           [["P10", "P50", "P90", "Revenue_P50"]].sum().reset_index().sort_values("P50", ascending=False))
    st.caption(f"{len(per):,} series, totals over {d.FORECAST_START:%Y-%m} to {d.FORECAST_END:%Y-%m}")
    st.dataframe(per, hide_index=True, column_config={c: st.column_config.NumberColumn(format="localized")
                                                       for c in ("P10", "P50", "P90", "Revenue_P50")})
    rows = f[["Date", "SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel", "P10", "P50", "P90"]]
    st.download_button("Download monthly forecast rows (CSV)", rows.assign(Date=rows["Date"].dt.strftime("%Y-%m"))
                       .to_csv(index=False), file_name="forecast_filtered.csv", mime="text/csv", key="acc_download")


def render(ctx) -> None:
    st.title("Forecast & accuracy")
    filter_note(ctx)
    f = ctx.filtered(ctx.frame("forecast"))
    h = ctx.filtered(ctx.frame("history"))
    if f.empty and h.empty:
        st.info("No forecast or history rows match the filters. Change or reset the filters in the sidebar.")
        return
    hl = d.headline(f, h)
    c = st.columns(4)
    c[0].metric("Forecast P50 (19 months)", units(hl["P50"]))
    c[1].metric("P10 to P90", f"{units(hl['P10'])} to {units(hl['P90'])}")
    c[2].metric("Demand, last 19 months of history", units(hl["history_demand"]))
    c[3].metric("Change P50 vs last 19 months", pct(hl["change"], signed=True))

    st.subheader("Forecast vs history")
    freq = granularity("acc_gran")
    tl = ctx.timeline(freq)
    st.plotly_chart(charts.timeline_figure(tl, "units",
                                           "Units_Demand history and forecast P50 with the P10-P90 band"),
                    key="acc_timeline")
    partial_note(tl, freq)
    accuracy(ctx)
    if f.empty:
        st.info("No forecast rows match the filters.")
    else:
        forecast_table(f)


if __name__ == "__main__":
    from dashboard.context import current

    render(current())
