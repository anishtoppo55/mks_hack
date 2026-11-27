"""Data health (training): issues by type and file, rows affected, before vs after cleaning."""
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard import charts
from dashboard.views import filter_note, units


def quality_report(ctx) -> None:
    """Overall status and failed checks of reports/data_quality.json, or how to build it."""
    report = ctx.optional_json("data_quality")
    if report is None:
        st.info("reports/data_quality.json is missing under the data root. Run `npm run quality` (or "
                "`make quality`) to build the data-quality report from the existing files, then reload this page.")
        return
    checks = pd.DataFrame(report.get("checks", []))
    failed = checks[~checks["passed"].astype(bool)] if not checks.empty else checks
    counts = report.get("counts", {})
    c = st.columns(4)
    c[0].metric("Data-quality status", str(report.get("status", "?")).upper())
    c[1].metric("Checks", units(counts.get("checks", len(checks))))
    c[2].metric("Failed checks", units(counts.get("failed", len(failed))))
    c[3].metric("Report built", str(report.get("generated_at", "?"))[:16].replace("T", " "))
    if len(failed):
        st.error(f"{len(failed)} failed checks")
        st.dataframe(failed.astype(str), hide_index=True)


def issues(ctx) -> None:
    """The cleaning issues with rows changed or flagged, all series."""
    cs = ctx.table("cleaning_summary")
    st.subheader("Issues by type and file (cleaning summary, all series)")
    c = st.columns(3)
    c[0].metric("Issues", units(len(cs)))
    c[1].metric("Rows changed or flagged", units(cs["Rows_Changed_Or_Flagged"].sum()))
    c[2].metric("Files with issues", units(cs["File"].nunique()))
    plot = cs.assign(Label=cs["Issue_ID"].astype(str) + ". " + cs["Issue"]).sort_values("Rows_Changed_Or_Flagged")
    fig = px.bar(plot, x="Rows_Changed_Or_Flagged", y="Label", color="File", orientation="h",
                 hover_data=["Category", "Rows_Before", "Action"], log_x=True,
                 title="Rows changed or flagged per issue (log scale)")
    fig.update_layout(height=max(400, 22 * len(plot)), yaxis_title="", margin=dict(t=50, b=10))
    st.plotly_chart(fig, key="health_issues")
    by = cs.groupby(["File", "Category"], as_index=False)["Rows_Changed_Or_Flagged"].sum()
    st.plotly_chart(charts.bar(by, "File", "Rows_Changed_Or_Flagged", "Category", "Rows affected by file and category",
                               barmode="stack"), key="health_issue_files")
    st.dataframe(cs, hide_index=True)


def register(ctx) -> None:
    """Anomaly register rows within the filters, by category, file and month."""
    reg = ctx.filtered(ctx.frame("anomalies"))
    st.subheader("Anomaly register rows within the filters")
    if reg.empty:
        st.info("No anomaly register rows match the filters.")
        return
    c1, c2 = st.columns(2)
    by_cat = reg.groupby("Category", observed=True).size().rename("Rows").reset_index()
    by_file = reg.groupby(["File", "Category"], observed=True).size().rename("Rows").reset_index()
    c1.plotly_chart(charts.bar(by_cat, "Category", "Rows", "Category", "Rows by category"), key="health_reg_cat")
    c2.plotly_chart(charts.bar(by_file, "File", "Rows", "Category", "Rows by file", barmode="stack"),
                    key="health_reg_file")
    monthly = reg.dropna(subset=["Date"]).groupby(["Date", "Category"], observed=True).size().rename("Rows").reset_index()
    st.plotly_chart(charts.bar(monthly, "Date", "Rows", "Category", "Register rows per month (rows affected over time)",
                               barmode="stack"), key="health_reg_month")
    st.caption(f"{len(reg):,} register rows; series filters use (SKU_ID, Region), rows without a region match on SKU.")


def before_after(ctx) -> None:
    """Raw audit figures vs the cleaned monthly table."""
    st.subheader("Before vs after cleaning")
    ov = ctx.table("dataset_overview")
    flags = ctx.frame("history_flags")
    hist = ctx.frame("history")
    raw = ov[ov["Dataset"] == "train"].iloc[0]
    dupes = int(hist.duplicated(["Date", "SKU_ID", "Region"]).sum())
    nulls = int(hist["Units_Demand"].isna().sum())
    comp = pd.DataFrame({
        "Measure": ["Rows", "Duplicate rows", "Missing cells", "Grain"],
        "Raw train.csv (reports/audit)": [units(raw["Rows"]), units(raw["Duplicate_Rows"]), units(raw["Missing_Cells"]),
                                          "one row per order line, mixed labels and dates"],
        "Cleaned clean_monthly.parquet": [units(len(hist)), units(dupes),
                                          f"{units(nulls)} Units_Demand (unknown units or missing rows)",
                                          "one row per Date x SKU x Region"],
    })
    st.dataframe(comp, hide_index=True)

    f = ctx.filtered(flags)
    if f.empty:
        st.info("No cleaned rows match the filters.")
    else:
        status = pd.concat([
            f["Units_Status"].astype(str).value_counts().rename_axis("Status").rename("Rows").reset_index()
            .assign(Column="Units_Status"),
            f["Demand_Status"].astype(str).value_counts().rename_axis("Status").rename("Rows").reset_index()
            .assign(Column="Demand_Status"),
        ])
        st.plotly_chart(charts.bar(status, "Column", "Rows", "Status", "Cleaned rows by status (within the filters)",
                                   barmode="stack"), key="health_status")
    c1, c2 = st.columns(2)
    c1.markdown("**Raw datasets (reports/audit/dataset_overview.csv)**")
    c1.dataframe(ov, hide_index=True)
    c2.markdown("**Raw audit findings (reports/audit/issue_register.csv)**")
    c2.dataframe(ctx.table("issue_register"), hide_index=True)


def render(ctx) -> None:
    st.title("Data health")
    filter_note(ctx)
    quality_report(ctx)
    issues(ctx)
    register(ctx)
    before_after(ctx)


if __name__ == "__main__":
    from dashboard.context import current

    render(current())
