"""Plotly figures shared by the dashboard views."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dashboard.data import FORECAST_END, FORECAST_START, HISTORY_END, covered_months

HISTORY_COLOR = "#1f4e79"
SOLD_COLOR = "#6c8ebf"
FORECAST_COLOR = "#d9822b"
BAND_COLOR = "rgba(217, 130, 43, 0.22)"
SHADE_COLOR = "rgba(217, 130, 43, 0.08)"
CATEGORY_COLORS = {
    "Data error": "#c0392b",
    "Real event": "#2e86c1",
    "Unknown": "#7f8c8d",
    "Master data error": "#8e44ad",
}


def mark_forecast(fig: go.Figure, label: str = "Forecast") -> go.Figure:
    """Shade the forecast window 2026-11..2028-05, label it and draw a line at the 2026-10/2026-11 boundary."""
    boundary = HISTORY_END + (FORECAST_START - HISTORY_END) / 2
    end = FORECAST_END + pd.offsets.MonthEnd(0)
    fig.add_shape(type="rect", xref="x", yref="paper", x0=boundary, x1=end, y0=0, y1=1,
                  fillcolor=SHADE_COLOR, line_width=0, layer="below")
    fig.add_shape(type="line", xref="x", yref="paper", x0=boundary, x1=boundary, y0=0, y1=1,
                  line=dict(color=FORECAST_COLOR, width=1.5, dash="dot"))
    fig.add_annotation(x=boundary + (end - boundary) / 2, y=1, xref="x", yref="paper", text=f"<b>{label}</b>",
                       showarrow=False, yanchor="bottom", font=dict(color=FORECAST_COLOR))
    fig.add_annotation(x=boundary, y=1, xref="x", yref="paper", text="History", showarrow=False,
                       xanchor="right", yanchor="bottom", xshift=-6, font=dict(color=HISTORY_COLOR))
    return fig


def _points(df: pd.DataFrame, color: str, label: str) -> dict:
    """x values and, for quarterly or yearly frames, markers (open for partial periods) and the month count in hover."""
    x = df["Plot_Date"] if "Plot_Date" in df else df["Date"]
    if "Months" not in df or (df["Months"] == 1).all():
        return dict(x=x)
    partial = df["Partial"].astype(bool).to_numpy()
    return dict(x=x, mode="lines+markers", customdata=df["Months"].to_numpy(),
                text=[covered_months(r) for r in df.itertuples()],
                marker=dict(color=color, size=8, symbol=["circle-open" if p else "circle" for p in partial]),
                hovertemplate=f"{label} %{{y:,.0f}}, %{{text}}<extra></extra>")


def _hover_period(tl: pd.DataFrame) -> str:
    """Hover header format naming the period ('2026-Q4', '2026'); points sit mid-period, so a date would mislead."""
    months = tl["Months"].max() if "Months" in tl and not tl.empty else 1
    return "%Y" if months > 3 else "%Y-Q%q" if months > 1 else "%b %Y"


def timeline_figure(tl: pd.DataFrame, metric: str = "units", title: str = "") -> go.Figure:
    """History and forecast on one x-axis from a dashboard.data.timeline frame.

    metric 'units': history Units_Demand (solid) and Units_Sold (dashed), forecast P50 with the P10-P90 band.
    metric 'revenue': history Revenue_USD and forecast Revenue_P50 (at 2026 prices).
    Points sit at Plot_Date when present; quarterly or yearly points get markers, open for partial periods.
    """
    hist = tl[tl["Part"] == "History"]
    fc = tl[tl["Part"] == "Forecast"]
    fig = go.Figure()
    if metric == "revenue":
        fig.add_trace(go.Scatter(name="Revenue (history)", line=dict(color=HISTORY_COLOR),
                                 y=hist["Revenue"], **_points(hist, HISTORY_COLOR, "Revenue")))
        fig.add_trace(go.Scatter(name="Revenue P50 (2026 prices)", line=dict(color=FORECAST_COLOR),
                                 y=fc["Revenue_P50"], **_points(fc, FORECAST_COLOR, "Revenue P50")))
        ytitle = "Revenue (USD)"
    else:
        fc_x = fc["Plot_Date"] if "Plot_Date" in fc else fc["Date"]
        fig.add_trace(go.Scatter(x=fc_x, y=fc["P90"], name="P90", line=dict(width=0), showlegend=False,
                                 hovertemplate="P90 %{y:,.0f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=fc_x, y=fc["P10"], name="P10-P90 band", fill="tonexty",
                                 fillcolor=BAND_COLOR, line=dict(width=0),
                                 hovertemplate="P10 %{y:,.0f}<extra></extra>"))
        fig.add_trace(go.Scatter(name="Units_Demand (unconstrained)", line=dict(color=HISTORY_COLOR),
                                 y=hist["Units_Demand"], **_points(hist, HISTORY_COLOR, "Units_Demand")))
        fig.add_trace(go.Scatter(name="Units_Sold", line=dict(color=SOLD_COLOR, dash="dash"),
                                 y=hist["Units_Sold"], **_points(hist, SOLD_COLOR, "Units_Sold")))
        fig.add_trace(go.Scatter(name="Forecast P50", line=dict(color=FORECAST_COLOR),
                                 y=fc["P50"], **_points(fc, FORECAST_COLOR, "P50")))
        ytitle = "Units"
    fig.update_layout(title=title or None, hovermode="x unified", yaxis_title=ytitle, margin=dict(t=60, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=-0.25), xaxis_hoverformat=_hover_period(tl))
    return mark_forecast(fig)


def bar(df: pd.DataFrame, x: str, y: str, color: str = None, title: str = "", orientation: str = "v",
        barmode: str = "group", text: str = None) -> go.Figure:
    """Plain bar chart helper with the dashboard layout."""
    fig = px.bar(df, x=x, y=y, color=color, orientation=orientation, barmode=barmode, title=title or None,
                 text=text, color_discrete_map=CATEGORY_COLORS if color == "Category" else None)
    fig.update_layout(margin=dict(t=50 if title else 10, b=10), legend_title_text="")
    return fig
