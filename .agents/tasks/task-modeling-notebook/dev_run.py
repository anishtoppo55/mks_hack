"""Fast dev loop: exec the notebook's code cells in one namespace (no Jupyter), stop at the first error.

Run from workspace root: venv/bin/python .agents/tasks/task-modeling-notebook/dev_run.py [last_cell_id] [extra_script]
Environment variables:
  DEV_FAST=1                 train LightGBM with 20 rounds instead of 300 (code check only, numbers are not meaningful)
  DEV_OUT=/tmp/mks3_smoke    redirect every write (reports/modeling, outputs, backtest_predictions.parquet) to this folder
  DEV_RUN_EXPERIMENTS=0|1    force RUN_EXPERIMENTS in the run options cell
"""
import importlib.util
import os
import resource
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
if dev_out:
    os.makedirs(dev_out, exist_ok=True)
    out_dir = dev_out.rstrip("/") + "/"


def patch(source, old, new, cell_id):
    assert old in source, f"dev_run: '{old}' not found in cell {cell_id}"
    return source.replace(old, new)


T0 = time.time()
for kind, payload in builder.CELLS:
    if kind != "code":
        continue
    cell_id, _, source, _ = payload
    if fast:
        source = source.replace("MAX_ROUNDS, CHECK = 300, [100, 150, 200, 250, 300]", "MAX_ROUNDS, CHECK = 20, [10, 20]")
        source = source.replace('DEFAULT_OBJ, DEFAULT_ROUNDS = "poisson", 300', 'DEFAULT_OBJ, DEFAULT_ROUNDS = "poisson", 20')
    if dev_out and cell_id == "setup":
        source = patch(source, 'OUT = "../reports/modeling/"', f'OUT = "{out_dir}"', cell_id)
        source = patch(source, 'OUTPUTS = "../outputs/"', f'OUTPUTS = "{out_dir}outputs/"', cell_id)
    if dev_out and cell_id == "save_backtest":
        source = patch(source, 'DATA + "backtest_predictions.parquet"', 'OUT + "backtest_predictions.parquet"', cell_id)
    if run_exp is not None and cell_id == "run_options":
        source = patch(source, "RUN_EXPERIMENTS = True ", f"RUN_EXPERIMENTS = {run_exp == '1'} ", cell_id)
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
    exec(open(sys.argv[2]).read(), ns)
print(f"\nDEV RUN DONE: {(time.time() - T0) / 60:.1f} minutes, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:,.0f} MB, "
      f"RUN_EXPERIMENTS={ns.get('RUN_EXPERIMENTS')}")
