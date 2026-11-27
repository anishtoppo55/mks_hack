"""Fast dev loop: exec the notebook's code cells in one namespace (no Jupyter), stop at the first error.

Run from workspace root: .venv/bin/python .agents/tasks/task-features-notebook/dev_run.py [last_cell_id] [extra_script]
Environment variables:
  DEV_OUT=/tmp/r5_base   redirect every write (features_train/test/pc_uplift.parquet, cold_start_base.csv,
                         feature_dictionary.csv, origin_summary.csv) to this folder. Inputs (clean_monthly etc.)
                         are still read from the real data/processed/ and reports/eda/ folders.
Without DEV_OUT the cells write to the REAL data/processed/ and reports/features/ folders (a warning is printed).
"""
import importlib.util
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("builder", os.path.join(HERE, "build_features_notebook.py"))
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)

import matplotlib
matplotlib.use("Agg")

dev_out = os.environ.get("DEV_OUT")
if dev_out:
    dev_out = os.path.abspath(dev_out)
    os.makedirs(dev_out, exist_ok=True)
    out_dir = dev_out.replace(os.sep, "/").rstrip("/") + "/"  # forward slashes: pasted into cell source
    print(f"dev_run: DEV_OUT set, every write goes to {out_dir}")
else:
    print("dev_run: WARNING, DEV_OUT is not set. The export and cold_start cells write to the REAL "
          "data/processed/ and reports/features/ folders.")


def patch(source, old, new, cell_id):
    assert old in source, f"dev_run: '{old}' not found in cell {cell_id}"
    return source.replace(old, new)


os.chdir(os.path.join(builder.ROOT, "notebooks"))
ns = {"display": lambda x: print(x.to_string() if hasattr(x, "to_string") else x)}
stop = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "-" else None
T0 = time.time()
for kind, payload in builder.CELLS:
    if kind != "code":
        continue
    cell_id, _, source, _ = payload
    if dev_out and cell_id == "setup":
        # OUT_FEAT (and its os.makedirs) now point at DEV_OUT
        source = patch(source, 'OUT_FEAT = "../reports/features/"', f'OUT_FEAT = "{out_dir}"', cell_id)
    if dev_out and cell_id == "cold_start":
        source = patch(source, 'DATA + "cold_start_base.csv"', 'OUT_FEAT + "cold_start_base.csv"', cell_id)
    if dev_out and cell_id == "export":
        for name in ["features_train.parquet", "features_test.parquet", "features_pc_uplift.parquet", "cold_start_base.csv"]:
            source = patch(source, f'DATA + "{name}"', f'OUT_FEAT + "{name}"', cell_id)
    if dev_out:
        for bad in ['"../reports/features/', 'DATA + "features_', 'DATA + "cold_start_base']:
            assert bad not in source, f"dev_run: unredirected write path {bad} in cell {cell_id}"
        for bad in ["to_csv(DATA", "to_parquet(DATA", "to_csv(EDA", "to_parquet(EDA", "to_csv(RAW", "to_parquet(RAW", "savefig("]:
            assert bad not in source, f"dev_run: unredirected write {bad} in cell {cell_id}"
    t = time.time()
    print(f"\n######## {cell_id}")
    exec(compile(source, cell_id, "exec"), ns)
    print(f"[{time.time() - t:.1f}s]")
    if cell_id == stop:
        break
if len(sys.argv) > 2:
    exec(open(sys.argv[2], encoding="utf-8").read(), ns)
print(f"\nDEV RUN DONE: {time.time() - T0:.1f} s" + (f", outputs in {out_dir}" if dev_out else ""))
