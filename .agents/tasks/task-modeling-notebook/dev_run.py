"""Fast dev loop: exec the notebook's code cells in one namespace (no Jupyter), stop at the first error.

Run from workspace root: .venv/bin/python .agents/tasks/task-modeling-notebook/dev_run.py [last_cell_id] [extra_script]
Environment variables:
  DEV_FAST=1                 train LightGBM with ROUND_GRID [10, 20] (and 20 rounds if DEFAULT_ROUNDS is a number); code check only
  DEV_OUT=/tmp/mks3_smoke    redirect every write (reports/modeling, outputs incl. outputs/runs, backtest_predictions.parquet) to this folder
  DEV_RUN_EXPERIMENTS=0|1    force RUN_EXPERIMENTS in the run options cell
  DEV_RUN_TAG=name           set RUN_TAG in the run options cell
  DEV_EXTRA_PARAMS='{...}'   set EXTRA_PARAMS in the run options cell (a Python dict literal)
  DEV_FEAT=/tmp/r5_base      read the 04 outputs (features_train/test/pc_uplift.parquet, cold_start_base.csv,
                             feature_dictionary.csv) from this folder instead of data/processed/ and reports/features/
                             (for example the DEV_OUT folder of the 04 dev_run.py). Other inputs stay at the real paths.
"""
import ast
import importlib.util
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("builder", os.path.join(HERE, "build_modeling_notebook.py"))
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)

import matplotlib
matplotlib.use("Agg")

os.chdir(os.path.join(builder.ROOT, "notebooks"))
ns = {"display": lambda x: print(x.to_string() if hasattr(x, "to_string") else x)}
stop = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "-" else None
fast = os.environ.get("DEV_FAST") == "1"
dev_out = os.environ.get("DEV_OUT")
run_exp = os.environ.get("DEV_RUN_EXPERIMENTS")
run_tag = os.environ.get("DEV_RUN_TAG")
extra = os.environ.get("DEV_EXTRA_PARAMS")
if dev_out:
    os.makedirs(dev_out, exist_ok=True)
    out_dir = dev_out.replace(os.sep, "/").rstrip("/") + "/"  # forward slashes: pasted into cell source
dev_feat = os.environ.get("DEV_FEAT")
# 04 outputs read by 05, per cell: (folder variable, file name)
FEAT_READS = {
    "load": [("DATA", "features_train.parquet"), ("DATA", "features_test.parquet"), ("FEAT", "feature_dictionary.csv")],
    "gbm_objectives": [("DATA", "features_pc_uplift.parquet")],
    "cold_lopo": [("DATA", "cold_start_base.csv")],
}
if dev_feat:
    feat_dir = os.path.abspath(dev_feat).replace(os.sep, "/").rstrip("/") + "/"
    for name in [n for reads in FEAT_READS.values() for _, n in reads]:
        assert os.path.exists(feat_dir + name), f"dev_run: DEV_FEAT file {feat_dir + name} does not exist"
    print(f"dev_run: DEV_FEAT set, the 04 feature tables are read from {feat_dir}")
    code_ids = {p[0] for k, p in builder.CELLS if k == "code"}
    assert set(FEAT_READS) <= code_ids, f"dev_run: DEV_FEAT cells missing in the builder: {set(FEAT_READS) - code_ids}"
if extra is not None:
    extra_val = ast.literal_eval(extra)
    assert isinstance(extra_val, dict), "DEV_EXTRA_PARAMS must be a dict literal"


def patch(source, old, new, cell_id):
    assert old in source, f"dev_run: '{old}' not found in cell {cell_id}"
    return source.replace(old, new)


def set_option(source, name, value):
    """Replace the value of a run option (its first `NAME = value   # comment` line), whatever its current default."""
    pat = re.compile(rf"^({re.escape(name)} = ).*?(\s+#.*)?$", re.M)
    assert pat.search(source), f"dev_run: option {name} not found in the run options cell"
    return pat.sub(lambda m: m.group(1) + value + (m.group(2) or ""), source, count=1)


T0 = time.time()
for kind, payload in builder.CELLS:
    if kind != "code":
        continue
    cell_id, _, source, _ = payload
    if fast and cell_id == "run_options":
        source = set_option(source, "ROUND_GRID", "[10, 20]")
        # a fixed DEFAULT_ROUNDS is cut to 20; None (rounds chosen from ROUND_GRID) is kept
        source = re.sub(r'^(DEFAULT_OBJ, DEFAULT_ROUNDS = "\w+", )\d+', r"\g<1>20", source, flags=re.M)
    if dev_out and cell_id == "setup":
        source = patch(source, 'OUT = "../reports/modeling/"', f'OUT = "{out_dir}"', cell_id)
        source = patch(source, 'OUTPUTS = "../outputs/"', f'OUTPUTS = "{out_dir}outputs/"', cell_id)
    if dev_out and cell_id == "run_options":
        source = patch(source, 'DATA + "backtest_predictions.parquet"', 'OUT + "backtest_predictions.parquet"', cell_id)
    if dev_feat and cell_id in FEAT_READS:
        for old, name in FEAT_READS[cell_id]:
            source = patch(source, f'{old} + "{name}"', f'"{feat_dir}{name}"', cell_id)
    if dev_feat:
        for bad in ['DATA + "features_', 'DATA + "cold_start_base', 'FEAT + "feature_dictionary', 'FEAT + "origin_summary']:
            assert bad not in source, f"dev_run: unredirected feature read {bad} in cell {cell_id}"
    if run_exp is not None and cell_id == "run_options":
        source = set_option(source, "RUN_EXPERIMENTS", str(run_exp == "1"))
    if run_tag is not None and cell_id == "run_options":
        source = set_option(source, "RUN_TAG", repr(run_tag))
    if extra is not None and cell_id == "run_options":
        source = set_option(source, "EXTRA_PARAMS", repr(extra_val))
    if dev_out:
        for bad in ['"../outputs/', '"../reports/modeling/', 'DATA + "backtest_predictions']:
            assert bad not in source, f"dev_run: unredirected write path {bad} in cell {cell_id}"
    t = time.time()
    print(f"\n######## {cell_id}")
    exec(compile(source, cell_id, "exec"), ns)
    print(f"[{time.time() - t:.1f}s]")
    if cell_id == stop:
        break
if len(sys.argv) > 2:
    exec(open(sys.argv[2], encoding="utf-8").read(), ns)
try:
    import resource  # Unix only
    peak = f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:,.0f} MB"
except ImportError:
    peak = "n/a"
print(f"\nDEV RUN DONE: {(time.time() - T0) / 60:.1f} minutes, peak RSS {peak}, "
      f"RUN_EXPERIMENTS={ns.get('RUN_EXPERIMENTS')}, RUN_ID={ns.get('RUN_ID')}")
