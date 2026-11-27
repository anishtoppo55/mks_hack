"""Check the numbers quoted in README.md and Project_report.md against the source files.

Run from the workspace root: .venv/bin/python .agents/tasks/task-docs-report/check_numbers.py

Read-only. It does not execute notebooks and does not run the pipeline. Notebook outputs and markdown are read
with nbformat. Each check computes a value from a source file, formats it the way the docs quote it, and confirms
that the formatted string appears in the doc. Doc text is whitespace-normalised, so line wrapping does not matter.
Prints one line per check and exits 1 if any check fails.
"""
import hashlib
import json
import os
import re
import subprocess
import sys

import nbformat
import pandas as pd
import pyarrow.parquet as pq

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
os.chdir(ROOT)

RESULTS = []


def norm(text):
    return re.sub(r"\s+", " ", text)


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


DOCS = {"README": read("README.md"), "REPORT": read("Project_report.md")}
DOCS_N = {k: norm(v) for k, v in DOCS.items()}


def nb_text(name):
    """Markdown and text outputs of an executed notebook, whitespace-normalised."""
    nb = nbformat.read(f"notebooks/{name}.ipynb", as_version=4)
    parts = []
    for cell in nb.cells:
        if cell.cell_type == "markdown":
            parts.append(cell.source)
        else:
            for out in cell.get("outputs", []):
                if out.get("output_type") == "stream":
                    parts.append(out.get("text", ""))
                elif "data" in out and "text/plain" in out["data"]:
                    parts.append(out["data"]["text/plain"])
    return norm("\n".join(parts))


def findings(path):
    return norm(json.load(open(path))["findings"])


def record(ok, label, detail):
    RESULTS.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {label}: {detail}")


def in_docs(label, text, docs=("README", "REPORT"), source_ok=True, source_detail=""):
    """Check that the source agrees (source_ok) and that the formatted text appears in each doc."""
    text_n = norm(text)
    missing = [d for d in docs if text_n not in DOCS_N[d]]
    ok = source_ok and not missing
    detail = f"'{text}'"
    if source_detail:
        detail += f" ({source_detail})"
    if not source_ok:
        detail += " | source disagrees"
    if missing:
        detail += f" | not found in {', '.join(missing)}"
    record(ok, f"[{'+'.join(docs)}] {label}", detail)


def from_source(label, doc_text, source_text, source_name, docs=("REPORT",)):
    """The doc quotes doc_text; the source file contains source_text."""
    ok = norm(source_text) in SOURCES[source_name]
    in_docs(label, doc_text, docs, ok, f"source {source_name}: '{source_text}'")


def table_row(doc, first_cell):
    """The whitespace-normalised table line of doc whose first cell is first_cell."""
    for line in DOCS[doc].splitlines():
        if line.startswith("| ") and norm(line).split(" | ")[0] == f"| {first_cell}":
            return norm(line)
    return None


def row_check(label, doc, first_cell, cells, source_ok=True):
    line = table_row(doc, first_cell)
    if line is None:
        record(False, f"[{doc}] {label}", f"no table row starting '| {first_cell} |'")
        return
    missing = [c for c in cells if f"| {c} |" not in line + " "]
    ok = source_ok and not missing
    record(ok, f"[{doc}] {label}", f"row '{first_cell}' has {cells}" + (f" | missing {missing}" if missing else "")
           + ("" if source_ok else " | source disagrees"))


def fint(x):
    return f"{int(round(x)):,}"


def fpct(x, sign=True):
    return f"{x * 100:+.1f}%" if sign else f"{x * 100:.1f}%"


# ---------------------------------------------------------------- sources
T = "student_data/test.csv"
test = pd.read_csv(T)
clean = pd.read_parquet("data/processed/clean_monthly.parquet")
register = pd.read_csv("data/processed/anomaly_register.csv", low_memory=False)
summary = pd.read_csv("reports/cleaning/cleaning_summary.csv")
issues = pd.read_csv("reports/audit/issue_register.csv")
overview = pd.read_csv("reports/audit/dataset_overview.csv").set_index("Dataset")
fdict = pd.read_csv("reports/features/feature_dictionary.csv")
origins = pd.read_csv("reports/features/origin_summary.csv")
runlog = pd.read_csv("outputs/runs/run_log.csv").set_index("run_id")
settings = json.load(open("outputs/runs/r5_level/settings.json"))
config = json.load(open("celeris_forecast/configs/r5_level.json"))
bm = pd.read_csv("reports/modeling/backtest_metrics.csv")
sub_path = "outputs/submission.csv"
sub = pd.read_csv(sub_path)
quant = pd.read_csv("outputs/forecast_quantiles.csv")
ftrain_meta = pq.ParquetFile("data/processed/features_train.parquet")
ftest_meta = pq.ParquetFile("data/processed/features_test.parquet")
fpc_meta = pq.ParquetFile("data/processed/features_pc_uplift.parquet")

SOURCES = {
    "02_cleaning": nb_text("02_cleaning"),
    "03_eda": nb_text("03_eda"),
    "04_features": nb_text("04_features"),
    "05_modeling": nb_text("05_modeling"),
    "audit": nb_text("audit"),
    "problem.md": norm(read("problem.md")),
    "problem_statement": norm(read(".agents/tasks/task-problem-analysis/problem_statement.txt")),
    "full_pipeline_002": findings(".agents/tasks/task-full-pipeline/features/FEAT-002.json"),
    "full_pipeline_003": findings(".agents/tasks/task-full-pipeline/features/FEAT-003.json"),
}

# ---------------------------------------------------------------- problem and test grid
n_test = len(test)
n_series = test.groupby(["SKU_ID", "Region"]).ngroups
months = sorted(test["Date"].unique())
in_docs("test rows", f"58,219 rows of `student_data/test.csv`", ("README",), n_test == 58219, f"{n_test:,}")
in_docs("test rows", f"{fint(n_test)} rows of `student_data/test.csv`", ("REPORT",))
in_docs("test series", f"covering {fint(n_series)} series", source_detail=f"{n_series:,} SKU x Region")
in_docs("forecast window", f"the {len(months)} months from {months[0]} to {months[-1]}",
        source_detail=f"{len(months)} months")
from_source("five workstreams", "1 Cleaning, 2 Anomalies, 3 Features & drivers, 4 Forecasting and 5 Dashboard",
            "1. Cleaning Profile all files", "problem_statement")
from_source("35 issues in problem.md", "35 numbered data-quality issues", "| 35 | Mixed date formats", "problem.md")
size_mb = os.path.getsize("student_data/train.csv") / 1e6
in_docs("train.csv size", f"({size_mb:.1f} MB)", ("REPORT",))
for ds, fname in [("train", "train.csv"), ("test", "test.csv"), ("sku", "sku_master.csv"),
                  ("stockouts", "inventory_stockouts.csv"), ("macro", "macro_indicators.csv"),
                  ("events", "events_calendar.csv"), ("sample_submission", "sample_submission.csv")]:
    r = overview.loc[ds]
    row_check(f"raw file {fname}", "REPORT", f"`{fname}`", [fint(r.Rows), str(int(r.Columns))])

# ---------------------------------------------------------------- audit
in_docs("audit tables", f"It writes {len(os.listdir('reports/audit'))} tables to `reports/audit/`", ("REPORT",))
in_docs("issue_register rows", f"({len(issues)} audit counts)", ("REPORT",))
cat = summary.groupby("Category").size()
for c in ["Data error", "Real event", "Unknown", "Master data error"]:
    row_check(f"issue category {c}", "REPORT", c, [str(cat[c])])
by_file = summary.groupby("File").size()
in_docs("issues by file",
        f"By file: {by_file['train']} issues in train, {by_file['macro']} in macro, {by_file['stockouts']} in "
        f"stockouts, {by_file['sku_master']} in sku_master and {by_file['events']} in events.", ("REPORT",))
in_docs("35 issues", f"the {len(summary)} issues by type and file", ("README",), len(summary) == 35)


def ic(label):
    return int(issues.loc[issues.Issue == label, "Count"].iloc[0])


DASH_LABEL = "Units_Sold is '-'"
audit_rows = [
    ("Repeated `Record_ID`: extra rows (2,946 exact copies)", fint(ic("Repeated Record_ID: extra rows")),
     ic("Repeated Record_ID: extra rows that are exact copies") == 2946),
    ("`Date` not in `YYYY-MM` format", fint(ic("Date not in YYYY-MM format")), True),
    ("`Region` not a clean value / missing",
     f"{fint(ic('Region not a clean value (excluding missing)'))} / {fint(ic('Region missing'))}", True),
    ("`SKU_ID` not canonical", fint(ic("SKU_ID not canonical")), True),
    ("`Units_Sold` missing / `-`", f"{fint(ic('Units_Sold missing'))} / {fint(ic(DASH_LABEL))}", True),
    ("Price about x100 vs the SKU-year median (dedup)", fint(ic("Price ~x100 vs SKU-year median (dedup)")), True),
    ("Price +6% in 2022-07 to 2022-12, real surcharge (dedup)",
     fint(ic("Price +6% in 2022-07 to 2022-12, real surcharge (dedup)")), True),
    ("Stockout `Fill_Rate_Pct` off by more than 0.15 points", fint(ic("Fill_Rate_Pct off by more than 0.15 points")),
     True),
    ("Test series with no train history / test rows after EOL",
     f"{ic('Series with no train history')} / {ic('Rows after EOL_Date')}", True),
]
for first, value, ok in audit_rows:
    row_check(f"audit count {first}", "REPORT", first, [value], ok)

# ---------------------------------------------------------------- cleaning
n_clean_series = clean.groupby(["SKU_ID", "Region"]).ngroups
in_docs("clean_monthly shape",
        f"has {fint(len(clean))} rows and {clean.shape[1]} columns for {fint(n_clean_series)} series from "
        f"{clean.Date.min():%Y-%m} to {clean.Date.max():%Y-%m}", ("REPORT",))
in_docs("anomaly register rows", f"`data/processed/anomaly_register.csv` ({fint(len(register))} rows", ("REPORT",))
rc = register.Category.value_counts()
in_docs("register by category",
        f"{fint(rc['Data error'])} data error, {fint(rc['Real event'])} real event, {fint(rc['Unknown'])} unknown "
        f"and {fint(rc['Master data error'])} master data error", ("REPORT",))
for _, r in summary.iterrows():
    row_check(f"cleaning issue {r.Issue_ID}", "REPORT", str(r.Issue_ID), [fint(r.Rows_Changed_Or_Flagged)])
us = clean.Units_Status.value_counts()
in_docs("unknown units", f"{fint(us['unknown_units'])} stay missing (`Units_Status = unknown_units`)", ("REPORT",))
in_docs("missing rows", f"{fint(us['missing_row'])} missing grid months", ("REPORT",))
in_docs("possible constraint cells", f"{fint(clean.Possible_Constraint.sum())} Electrical", ("REPORT",))
for doc_text, src in [
    ("722 matched exactly one gap", "722 gap matches, 15 SKU + customer fallbacks"),
    ("2,545 were rebuilt as revenue / price, 20 came from the stockout file",
     "2,545 rebuilt, 20 from stockouts, 979 left missing"),
    ("In 5,804 stockout months", "5,804 demand = requested, 1,048 back-order months reduced"),
    ("3,682 double loads", "3,682 dropped (2,946 copies, 732 with different units, 4 load time only)"),
    ("the 178 back-ordered units of 2026-10", "178 back-ordered units ship in 2026-11"),
]:
    from_source("cleaning text", doc_text, src, "02_cleaning" if "178" not in doc_text else "03_eda")

# ---------------------------------------------------------------- EDA
for doc_text, src in [
    ("COVID -44.3%", "COVID -44.3%"), ("36.1% below demand", "36.1% below demand"),
    ("2022-12 +31.7% pre-buy", "2022-12 +31.7% pre-buy"), ("Europe August -50.4%", "Europe August -50.4%"),
    ("North America July -35.8%", "North America July -35.8%"),
    ("Asia Pacific February -30.2%", "Asia Pacific February -30.2%"),
    ("Latin America December -25.9%", "Latin America December -25.9%"), ("Ramadan -9.4%", "Ramadan -9.4%"),
    ("Smooth 2,198 series (72.5% of volume), intermittent 744 (24.1%), erratic 102, lumpy 39",
     "Smooth 2,198 (72.5% of volume), intermittent 744 (24.1%), erratic 102, lumpy 39"),
    ("513 intermittent series", "513 intermittent series"),
    ("EV 0% to 9.9% of demand", "EV 0% to 9.9% of demand"),
    ("-4.2% a year over 2023 to 2025 and +2.0% in 2026", "-4.2% a year over 2023 to 2025 and +2.0% in 2026"),
    ("21 of 56 family x indicator pairs survive", "21 of 56 pairs survive"),
    ("Lost units 0.69% of demand, 70% in Electrical Assemblies", "Lost units 0.69% of demand, 70% in ELA"),
    ("at 0.78 of the normal level", "at 0.78 of normal level"),
    ("0.44, 0.92, 1.19 and 1.41", "0.44, 0.92, 1.19, 1.41"),
    ("falls to 0.59 before EOL", "falls to 0.59 before EOL"),
    ("order-cycle changes (92 of 2,765 series)", "92 of 2,765 series"),
    ("Helios India +21.4%", "Helios India +21.4%"), ("-76.5% in 2023-10/11", "-76.5% in 2023-10/11"),
    ("The 600 `Likely_Zero_Order` cells", "600 cells"),
]:
    from_source("EDA", doc_text, src, "03_eda")
n_classes = pd.read_csv("reports/eda/intermittency_by_series.csv")
in_docs("EDA class total", "Smooth 2,198", ("REPORT",), len(n_classes) == 2198 + 744 + 102 + 39,
        f"{len(n_classes):,} history series in intermittency_by_series.csv")

# ---------------------------------------------------------------- features
train_rows, train_cols = ftrain_meta.metadata.num_rows, len(ftrain_meta.schema_arrow)
test_rows, test_cols = ftest_meta.metadata.num_rows, len(ftest_meta.schema_arrow)
tr = origins[origins.role != "test"]
n_orig = len(tr)
o_first, o_last = tr.Origin.min()[:7], tr.Origin.max()[:7]
in_docs("training table", f"{fint(train_rows)} rows x {train_cols} columns, {n_orig} origins", ("README",))
in_docs("training table", f"`features_train.parquet`, {fint(train_rows)} rows x {train_cols} columns", ("REPORT",))
in_docs("origins", f"{n_orig} quarterly origins from {o_first} to {o_last}", ("REPORT",))
in_docs("test table", f"{fint(test_rows)} x {test_cols}", ("README",))
in_docs("test table", f"{fint(test_rows)} rows x {test_cols} columns in `test.csv` order", ("REPORT",))
in_docs("uplift table", f"`features_pc_uplift.parquet` ({fint(fpc_meta.metadata.num_rows)} rows)", ("REPORT",))
w = pd.read_parquet("data/processed/features_train.parquet", columns=["w_train"]).w_train.mean()
in_docs("w_train share", f"`w_train = 1` on {w * 100:.2f}% of rows", ("REPORT",))
in_docs("dictionary rows", f"`reports/features/feature_dictionary.csv`, {len(fdict)} rows", ("REPORT",))
for g, n in fdict.group.value_counts().items():
    row_check(f"feature group {g}", "REPORT", g, [str(n)])
n_feat = len(settings["chosen"]["features"])
n_featcols = int((~fdict.group.isin(["key", "target"])).sum())
in_docs("model features", f"The model uses **{n_feat} features**: the {n_featcols} feature columns without `year`",
        ("REPORT",), n_feat == n_featcols - 1 + 2 and "year" not in settings["chosen"]["features"])
gt = fdict.loc[fdict.group == "group_trend", "column"].tolist()
in_docs("group-trend features", "`" + "`, `".join(gt[:-1]) + "`, `" + gt[-1] + "`", ("REPORT",),
        set(gt) <= set(settings["chosen"]["features"]))
for doc_text, src, name in [
    ("between 0.979 and 1.009", "lie between 0.979 and 1.009", "04_features"),
    ("Across 623 group-origin pairs the trend correlates -0.205", "across 623 group-origin pairs the trend correlates -0.205",
     "04_features"),
    ("the 55,670 rows", "the 55,670 rows of the 2023-03 origin were rebuilt", "04_features"),
    ("all 98 other columns are identical", "all 98 other columns are identical", "04_features"),
    ("450 values", "450 values", "04_features"),
    ("with 0 mismatches", "with 0 mismatches", "04_features"),
    ("all 3,083 history series agree", "All 3,083 history series agree", "04_features"),
    ("49.6 MB on disk", "(49.6 MB)", "04_features"),
    ("326 MB in memory", "326 MB", "05_modeling"),
]:
    from_source("features text", doc_text, src, name)

# ---------------------------------------------------------------- modelling: folds and baselines


def m(model, fold, level="overall", group=None, col="WAPE"):
    q = (bm.model == model) & (bm.fold == fold) & (bm.level == level)
    if group is not None:
        q &= bm.group.astype(str) == str(group)
    return float(bm.loc[q, col].iloc[0])


bt_folds = ["2023-03", "2023-09", "2024-03"]
in_docs("backtest folds", "2023-03, 2023-09 and 2024-03 (168,490 scored rows)", ("REPORT",),
        int(m("final_round", "pooled_backtest", col="rows")) == 168490
        and sorted(o[:7] for o in origins.loc[origins.role == "backtest", "Origin"]) == bt_folds)
in_docs("holdout fold", "2025-03 (57,614 scored rows)", ("REPORT",),
        int(m("final_round", "2025-03", col="rows")) == 57614
        and origins.loc[origins.role == "holdout", "Origin"].str[:7].tolist() == ["2025-03"])
in_docs("seasonal naive", f"pooled backtest WAPE of {m('snaive', 'pooled_backtest'):.3f} (holdout "
        f"{m('snaive', '2025-03'):.3f})", ("REPORT",))
in_docs("12-month mean", f"the 12-month mean {m('ma12', 'pooled_backtest'):.3f} (holdout {m('ma12', '2025-03'):.3f})",
        ("REPORT",))
in_docs("snaive in run_log", "0.389", ("REPORT",), abs(runlog.loc["r5_level", "snaive_backtest"] - 0.389) < 0.0005)
from_source("Croston, SBA, TSB", "(Croston 1.0035, SBA 0.9923, TSB 0.9991)",
            "f_croston 1.0049 1.0034 1.0024 1.0327 1.0035", "05_modeling")
for doc_text, src in [("uplift 0.2923 vs 0.2922", "0.2923 against 0.2922"),
                      ("(without them 0.2952)", "raises the pooled backtest WAPE from 0.2922 to **0.2952**"),
                      ("0.3794 vs 0.3997", "WAPE 0.3794 with the feature vs 0.3997 without"),
                      ("the model forecast 9,134 units", "the holdout model forecasts 9,134 units")]:
    from_source("experiments", doc_text, src, "05_modeling")

# ---------------------------------------------------------------- modelling: iteration table
expect_change = {"baseline": ("poisson", 300, 85), "r2_rounds": ("poisson", 1200, 85),
                 "r3_tweedie": ("tweedie", 800, 85), "r5_level": ("tweedie", 800, 91),
                 "r6_origins": ("tweedie", 1200, 91)}
for run, (obj, rounds, feats) in expect_change.items():
    r = runlog.loc[run]
    ok = r.lgb_objective == obj and int(r.rounds) == rounds and int(r.features) == feats
    cells = [f"{r.WAPE_backtest:.4f}", f"{r.WAPE_holdout:.4f}", fpct(r.bias_backtest), fpct(r.bias_holdout),
             f"{r.minutes:.1f}"]
    row_check(f"run_log {run}", "REPORT", f"`{run}`", cells, ok)
in_docs("baseline lr", "Poisson, learning rate 0.1, 300 rounds, 85 features", ("REPORT",),
        runlog.loc["baseline", "EXTRA_PARAMS"] == "{}" and config["lgb_base_params"]["learning_rate"] == 0.1)
in_docs("r2 lr", "Learning rate 0.03, 1,200 rounds", ("REPORT",),
        json.loads(runlog.loc["r2_rounds", "EXTRA_PARAMS"]) == {"learning_rate": 0.03})
in_docs("r3 tweedie", "Tweedie, variance power 1.5, 800 rounds", ("REPORT",),
        json.loads(runlog.loc["r3_tweedie", "EXTRA_PARAMS"]).get("tweedie_variance_power") == 1.5)
r6 = runlog.loc["r6_origins"]
in_docs("r6 origins", f"monthly origins ({int(r6.train_origins)} origins, {fint(r6.train_rows)} training rows)",
        ("REPORT",), r6.origin_step == 1.0)
in_docs("r5 vs r6 holdout", f"({runlog.loc['r5_level', 'WAPE_holdout']:.5f}, against {r6.WAPE_holdout:.5f} for "
        "r6_origins)",
        ("REPORT",), runlog.loc["r5_level", "WAPE_holdout"] < r6.WAPE_holdout
        and runlog.bias_holdout.abs().idxmin() == "r5_level")
gain = runlog.loc["r5_level", "WAPE_backtest"] - r6.WAPE_backtest
in_docs("r6 backtest gain", f"`r6_origins` is {gain:.4f} better on the backtest", ("REPORT",), 0 < gain < 0.001)
branch = subprocess.run(["git", "branch", "--list", "r6-origins"], capture_output=True, text=True).stdout.strip()
in_docs("r6 branch", "git branch `r6-origins`", source_ok=branch.endswith("r6-origins"),
        source_detail=f"git branch --list: '{branch}'")

# ---------------------------------------------------------------- r5_level metrics (README)
r5 = runlog.loc["r5_level"]
in_docs("r5 metrics", f"pooled backtest WAPE {r5.WAPE_backtest:.6f}, holdout WAPE {r5.WAPE_holdout:.6f}, bias "
        f"{r5.bias_backtest:.6f} (backtest) and {r5.bias_holdout:+.6f} (holdout), {int(r5.rounds)} rounds, P50 total "
        f"{fint(r5.units_P50)} units", ("README",))
in_docs("r5 runtime", "about 18 minutes", source_ok=round(r5.minutes) == 18, source_detail=f"{r5.minutes} min")

# ---------------------------------------------------------------- accuracy breakdown
fam = bm[(bm.model == "final") & (bm.fold == "pooled_all") & (bm.level == "Product_Family")].set_index("group")
reg = bm[(bm.model == "final") & (bm.fold == "pooled_all") & (bm.level == "Region")].set_index("group")
cls = bm[(bm.model == "final") & (bm.fold == "pooled_all") & (bm.level == "SB_Class_24")].set_index("group")
in_docs("family range", f"every family ({fam.WAPE.min():.3f} for {fam.WAPE.idxmin()} to {fam.WAPE.max():.3f} for "
        f"{fam.WAPE.idxmax()})", ("REPORT",))
in_docs("region range", f"every region ({reg.WAPE.min():.3f} for {reg.WAPE.idxmin()} to {reg.WAPE.max():.3f} for "
        f"{reg.WAPE.idxmax()})", ("REPORT",))
in_docs("weak classes", f"`too_few_orders` ({cls.WAPE['too_few_orders']:.3f}) and `no_history` "
        f"({cls.WAPE['no_history']:.3f}", ("REPORT",))
beats = True
for level in ["Product_Family", "Region", "h_bucket", "SB_Class_24", "h"]:
    s = bm[(bm.fold == "pooled_all") & (bm.level == level)].pivot_table(index="group", columns="model", values="WAPE")
    beats &= bool((s["final"] < s["snaive"]).all() and (s["final"] < s["ma12"]).all())
from_source("beats baselines (customers from notebook output)", "every single horizon and every customer",
            "Customers where a baseline beats the final candidate: []", "05_modeling")
in_docs("beats baselines (CSV)", "beats both baselines in every family", ("REPORT",), beats)
h1, h16 = m("final", "pooled_all", "h", 1), m("final", "pooled_all", "h", 16)
hmax = bm[(bm.model == "final") & (bm.fold == "pooled_all") & (bm.level == "h")].set_index("group").WAPE.idxmax()
in_docs("horizon endpoints", f"from {h1:.3f} at h=1 to {h16:.3f} at h=16", ("REPORT",), str(hmax) == "16")

# ---------------------------------------------------------------- bias analysis
fr = bm[(bm.model == "final_round") & (bm.level == "Region")].pivot_table(index="group", columns="fold", values="bias")
ff = bm[(bm.model == "final_round") & (bm.level == "Product_Family")].pivot_table(index="group", columns="fold",
                                                                                  values="bias")
in_docs("regions flip sign", "All 6 regions under-forecast in every backtest fold and over-forecast in the holdout",
        ("REPORT",), bool((fr[bt_folds] < 0).all().all() and (fr["2025-03"] > 0).all() and len(fr) == 6))
in_docs("families holdout", "All 7 families over-forecast in the holdout", ("REPORT",),
        bool((ff["2025-03"] > 0).all() and len(ff) == 7))
neg = int((ff["pooled_backtest"] < 0).sum())
ptc = ff.loc["Powertrain Components"]
in_docs("families backtest", f"{neg} of 7 families under-forecast pooled; the exception is Powertrain Components "
        f"({fpct(ptc['pooled_backtest'])})", ("REPORT",), bool(ptc["2023-03"] > 0 and ptc["2024-03"] > 0))
sn_bt = [m("snaive", f, col="bias") for f in bt_folds]
in_docs("seasonal naive bias", f"{fpct(m('snaive', 'pooled_backtest', col='bias'))} pooled over the backtest folds "
        f"({fpct(max(sn_bt))} to {fpct(min(sn_bt))} per fold) and {fpct(m('snaive', '2025-03', col='bias'))} on the "
        "holdout", ("REPORT",))
from_source("growth over level", "Demand grew 6% to 8% over its 12-month level",
            "2023-03 1.0615 1.0131 0.9871 2023-09 1.0815 0.9942 1.0037 2024-03 1.0751 1.0151 0.9931 "
            "2025-03 0.9481 0.9975 0.9900", "05_modeling")
in_docs("bias h 1-3", f"({fpct(m('final_round', 'pooled_backtest', 'h_bucket', '1-3', 'bias'))} pooled backtest, "
        f"{fpct(m('final_round', '2025-03', 'h_bucket', '1-3', 'bias'))} holdout)", ("REPORT",))
in_docs("bias h 13-19", f"({fpct(m('final_round', 'pooled_backtest', 'h_bucket', '13-19', 'bias'))} backtest)",
        ("REPORT",))

# ---------------------------------------------------------------- final fit, rules, quantiles, submission
ffit = settings["chosen"]["final_fit"]
in_docs("final fit", f"trained on {fint(ffit['train_rows'])} rows ({ffit['train_origins']} origins up to "
        f"{ffit['last_train_date']})", ("REPORT",))
in_docs("final fit time", f"{int(ffit['rounds'])} rounds, in {round(ffit['seconds'])} s", ("REPORT",),
        settings["chosen"]["lgb_params"]["tweedie_variance_power"] == 1.5
        and settings["chosen"]["lgb_params"]["learning_rate"] == 0.03)
from_source("top features", "`y_same_month_mean2` (0.489), `nz_mean_12` (0.216) and `y_same_month` (0.119)",
            "'y_same_month_mean2': 0.489, 'nz_mean_12': 0.216, 'y_same_month': 0.119", "05_modeling")
in_docs("orion factor", f"x {settings['chosen']['orion_factor']:.3f}, calibrated", ("REPORT",),
        settings["options"]["ORION_FACTOR"] is None)
in_docs("cold base", "ramp x `base_taper`", ("REPORT",),
        settings["chosen"]["cold_base"] == "base_taper" and settings["options"]["COLD_BASE"] is None)
in_docs("taper factor", "`PRED_TAPER_FACTOR` null", ("REPORT",),
        settings["options"]["PRED_TAPER_FACTOR"] is None and settings["chosen"]["taper_factor"] is None)
in_docs("dormant rule", "304 rows of 16 series", ("REPORT",), settings["chosen"]["zero_rule"]["dormant"] is True)
for doc_text, src in [
    ("4,975 units to 0", "EOL zero: 156 rows of 18 series, units 4,975.2 -> 0.0"),
    ("117 rows of 10 series", "cold start ramp: 117 rows of 10 series, units 2,973.4 -> 9,303.7"),
    ("2,973 to 9,304 units", "units 2,973.4 -> 9,303.7"),
    ("(`base_taper` 0.5300, `base_family_norm` 0.5218", "(best base_family_norm, WAPE 0.5218 vs base_taper 0.5300)"),
    ("124 rows of 62 series", "Orion NA shutdown 124 62 5,832.9785 1,115.4555"),
    ("5,833 to 1,115 units", "Orion NA shutdown 124 62 5,832.9785 1,115.4555"),
    ("126 units to 0", "dormant zero 304 16 126.4204 0.0000"),
    ("18 leave-one-pair-out SKU totals", "leave-one-pair-out base_taper, 18 SKU totals"),
    ("108 backtest run-out rows", "model on 108 backtest run-out rows"),
    ("WAPE of 0.530 in leave-one-pair-out", "base_taper 0.5300"),
    ("under-forecast EV family x powertrain groups by about 15% to 25%",
     "the under-forecast of EV family x powertrain groups (15% to 25% in the backtest)"),
]:
    from_source("rules and quantile text", doc_text, src, "05_modeling")
in_docs("coverage", f"{fpct(r5.holdout_below_P10, False)} of actuals fall below P10 and "
        f"{fpct(r5.holdout_below_P90, False)} below P90", ("REPORT",),
        abs(r5.holdout_below_P10 - settings["metrics"]["holdout_below_P10"]) < 1e-12)
in_docs("coverage limitation", f"({fpct(r5.holdout_below_P10, False)} below P10, {fpct(r5.holdout_below_P90, False)} "
        "below P90)", ("REPORT",))
md5 = hashlib.md5(open(sub_path, "rb").read()).hexdigest()
in_docs("submission md5", md5, source_ok=md5 == "5f03b9b3050d859ce78e06c6ed6dbbd4", source_detail=md5)
total = int(sub.Units_Sold_Forecast.sum())
in_docs("submission rows and units", f"has {fint(len(sub))} rows in `test.csv` order and {fint(total)} units",
        ("REPORT",), list(sub.columns) == ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]
        and (sub[["Date", "SKU_ID", "Region"]].values == test[["Date", "SKU_ID", "Region"]].values).all())
in_docs("submission total", f"P50 total {fint(total)}", ("README",), total == int(r5.units_P50))
qs = quant[["P10", "P50", "P90"]].sum()
in_docs("quantile totals", f"P10 {fint(qs.P10)}, P50 {fint(qs.P50)} and P90 {fint(qs.P90)}", ("REPORT",),
        int(qs.P10) == int(r5.units_P10) and int(qs.P90) == int(r5.units_P90) and int(qs.P50) == total)
yr = quant.groupby(quant.Date.astype(str).str[:4]).P50.sum()
in_docs("P50 by year", f"{fint(yr['2026'])} units (2026, 2 months), {fint(yr['2027'])} (2027) and {fint(yr['2028'])} "
        "(2028, 5 months)", ("REPORT",))
a2025 = clean.loc[clean.Date.dt.year == 2025, "Units_Demand"].sum()
in_docs("2027 vs 2025", f"{(yr['2027'] / a2025 - 1) * 100:.1f}% above the 2025 actual demand ({fint(yr['2027'])} vs "
        f"{fint(a2025)}", ("REPORT",))
in_docs("holdout bias limitation", f"over-forecast the holdout by {fpct(r5.bias_holdout, False)}", ("REPORT",))

# ---------------------------------------------------------------- pipeline and tests
from_source("fast run checks", "183 of 183 data-quality checks", "pass 183/183", "full_pipeline_003")
from_source("stage parity", "bit for bit", "all 22 tables equal by content", "full_pipeline_002")
from_source("fast parity", "byte-identical to the notebook code", "submission.csv and forecast_quantiles.csv "
            "byte-identical to dev_run.py DEV_FAST=1", "full_pipeline_003")
from_source("memory clean+eda+features", "1.72 GB for clean, eda and features", "peak RSS 1.72 GB",
            "full_pipeline_002", ("README",))
from_source("memory fast run", "1.88 GB for a fast end-to-end run", "peak RSS 1.88 GB", "full_pipeline_003",
            ("README",))
from_source("full mode not run in package", "less than 3 GB of memory was free", "Full-mode reproduction NOT run",
            "full_pipeline_003")
from_source("customer switches", "23 of the 3,093 series", "23 customer switches", "04_features", ("README",))
n_all_series = len(set(zip(test.SKU_ID, test.Region)) | set(zip(clean.SKU_ID, clean.Region)))
in_docs("series in history or forecast", f"of the {fint(n_all_series)} series", ("README",))


def collected(marker):
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "--collect-only", "-p", "no:cacheprovider", "-m", marker],
                         capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                                                               "MPLCONFIGDIR": "/tmp/mpl"}).stdout
    mt = re.search(r"(\d+)(?:/\d+)? tests? collected", out)
    return int(mt.group(1)) if mt else -1


n_fast, n_slow = collected("not slow"), collected("slow")
in_docs("fast tests", f"{n_fast} tests", ("README",), source_detail=f"pytest collects {n_fast} not-slow tests")
in_docs("fast tests", f"`make test` runs {n_fast} fast tests", ("REPORT",))
in_docs("slow tests", f"{n_slow} real-data parity tests", source_detail=f"pytest collects {n_slow} slow tests")
n_dash = len(subprocess.run([sys.executable, "-m", "pytest", "-q", "--collect-only", "-p", "no:cacheprovider", "-m",
                             "dashboard", "tests/test_dashboard_data.py", "tests/test_dashboard_app.py"],
                            capture_output=True, text=True,
                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "MPLCONFIGDIR": "/tmp/mpl"}
                            ).stdout.split("::")) - 1
in_docs("dashboard tests", f"the {n_dash} dashboard data and app tests", ("README",))
from_source("dashboard views", "5 required views", "5. Dashboard The 5 required views", "problem_statement")
optional = ["macro_lags", "stockouts", "what_if", "procurement", "lifecycle", "exceptions", "downloads"]
required = ["overview_training", "overview_prediction", "data_health", "demand_explorer", "anomaly_monitor",
            "forecast_accuracy"]
have = {f[:-3] for f in os.listdir("dashboard/views") if f.endswith(".py")}
in_docs("dashboard views", "the 5 required views", ("REPORT",), set(required) <= have,
        "executive overview has a history and a forecast page")
in_docs("dashboard optional views", f"{len(optional)} optional views", ("REPORT",), set(optional) <= have,
        ", ".join(optional))

# ---------------------------------------------------------------- style and links
for name, text in DOCS.items():
    bad = [(i + 1, ch) for i, line in enumerate(text.splitlines()) for ch in line if ch in "\u2013\u2014"]
    record(not bad, f"[{name}] no em or en dashes", f"{len(bad)} found" + (f" first at line {bad[0][0]}" if bad else ""))
    links = re.findall(r"\]\(([^)#\s]+)", text)
    rel = [l for l in links if not re.match(r"[a-z]+://", l)]
    broken = [l for l in rel if not os.path.exists(l)]
    record(not broken, f"[{name}] relative links resolve", f"{len(rel)} links" + (f" | broken {broken}" if broken else ""))
readmes = [f for f in os.listdir(".") if f.lower() == "readme.md"]
record(readmes == ["README.md"], "[ROOT] one readme", f"{readmes}")

failed = RESULTS.count(False)
print(f"\n{len(RESULTS) - failed} of {len(RESULTS)} checks passed")
sys.exit(1 if failed else 0)
