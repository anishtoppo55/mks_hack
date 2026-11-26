"""Macro lead/lag (training): correlation heatmap of indicator x lag per family and the macro series."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard import charts
from dashboard.views import filter_note

WINDOWS = {
    "Corr_Full": "Full history",
    "Corr_ExCOVID": "Excluding COVID (2020-01 to 2021-06)",
    "Corr_2021H2_2022": "2021-H2 to 2022",
    "Corr_2023_2026": "2023 to 2026",
}
# best-lag column of macro_best_lag.csv for each window (the other windows show the ex-COVID best lag)
BEST_COL = {"Corr_Full": "Best_Lag_Full"}


def heatmap(xc: pd.DataFrame, best: pd.DataFrame, family: str, window: str) -> go.Figure:
    """Indicator x lag heatmap of one correlation window with the best lag marked (bold, star when it survives)."""
    sub = xc[xc["Product_Family"] == family]
    grid = sub.pivot(index="Indicator", columns="Lag", values=window)
    best_col = BEST_COL.get(window, "Best_Lag_ExCOVID")
    b = best[best["Product_Family"] == family].set_index("Indicator")
    text = grid.map(lambda v: f"{v:.2f}")
    for ind in grid.index:
        if ind in b.index:
            lag = int(b.loc[ind, best_col])
            mark = " *" if bool(b.loc[ind, "Survives"]) else ""
            text.loc[ind, lag] = f"<b>[{grid.loc[ind, lag]:.2f}]{mark}</b>"
    fig = px.imshow(grid, color_continuous_scale="RdBu", zmin=-1, zmax=1, aspect="auto",
                    labels=dict(x="Lag (months the indicator leads demand)", y="", color="Corr"))
    fig.update_traces(text=text.to_numpy(), texttemplate="%{text}", hovertemplate="%{y}, lag %{x}: %{z:.3f}"
                      "<extra></extra>")
    fig.update_layout(title=f"{family}: {WINDOWS[window]}", xaxis=dict(tickmode="linear"),
                      margin=dict(t=50, b=10), height=420)
    return fig


def macro_figure(macro: pd.DataFrame, indicators: list, rebase: bool) -> go.Figure:
    """Macro indicators 2019-01 to 2028-05 with the forecast window shaded."""
    fig = go.Figure()
    for ind in indicators:
        s = macro[ind]
        y = s / s.iloc[0] * 100 if rebase and s.iloc[0] else s
        fig.add_trace(go.Scatter(x=macro["Date"], y=y, name=ind))
    fig.update_layout(hovermode="x unified", yaxis_title="Index (2019-01 = 100)" if rebase else "Value",
                      margin=dict(t=40, b=10), legend=dict(orientation="h", y=-0.2))
    return charts.mark_forecast(fig, "Forecast window (macro outlook)")


def render(ctx) -> None:
    st.title("Macro lead/lag")
    filter_note(ctx)
    xc = ctx.frame("macro_lags")
    best = ctx.frame("macro_best_lag")
    families = sorted(xc["Product_Family"].unique())
    in_filter = set(ctx.filtered(ctx.keys)["Product_Family"])
    families = [f for f in families if f in in_filter] or families
    st.caption("Correlation of family like-for-like log YoY demand with the 12-month change of each indicator "
               "(Auto_Production_YoY_Pct as its level) shifted by 0 to 6 months. Source: "
               "reports/eda/macro_lag_correlations.csv; best lags from reports/eda/macro_best_lag.csv.")
    c1, c2 = st.columns(2)
    family = c1.selectbox("Product family", families, key="macro_family")
    window = c2.selectbox("Correlation window", list(WINDOWS), format_func=lambda w: f"{w}: {WINDOWS[w]}",
                          index=1, key="macro_window")
    st.plotly_chart(heatmap(xc, best, family, window), key="macro_heatmap")
    best_col = BEST_COL.get(window, "Best_Lag_ExCOVID")
    st.caption(f"[value] marks the best lag ({best_col}); * means the lag survives the EDA checks (significant "
               "ex-COVID, same sign in both halves, |corr| at least 0.3 in each half).")

    b = best[best["Product_Family"] == family]
    c = st.columns(3)
    c[0].metric("Indicators with a surviving lag", f"{int(b['Survives'].sum())} of {len(b)}")
    top = b.loc[b["Corr_ExCOVID"].abs().idxmax()] if len(b) else None
    if top is not None:
        c[1].metric("Strongest ex-COVID indicator", str(top["Indicator"]))
        c[2].metric("Its lag and correlation", f"{int(top['Best_Lag_ExCOVID'])} months, {top['Corr_ExCOVID']:+.2f}")
    with st.expander("Best lags for the family (macro_best_lag.csv)"):
        st.dataframe(b.drop(columns=["Product_Family"]), hide_index=True)

    st.subheader("Macro indicators, history and outlook")
    macro = ctx.frame("macro")
    inds = [c for c in macro.columns if c not in ("Date", "Year", "Month")]
    c1, c2 = st.columns([3, 1])
    chosen = c1.multiselect("Indicators", inds, default=inds[:3], key="macro_indicators")
    rebase = c2.checkbox("Rebase to 2019-01 = 100", value=True, key="macro_rebase")
    if chosen:
        st.caption(f"data/processed/macro_clean.parquet: {len(macro)} months, {macro['Date'].min():%Y-%m} to "
                   f"{macro['Date'].max():%Y-%m}")
        st.plotly_chart(macro_figure(macro, chosen, rebase), key="macro_series")
    else:
        st.info("Select at least one indicator.")


if __name__ == "__main__":
    from dashboard.context import current

    render(current())
