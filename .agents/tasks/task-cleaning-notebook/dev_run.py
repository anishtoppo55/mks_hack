"""Fast dev loop: exec the notebook's code cells in one namespace (no Jupyter), stop at the first error.

Run from workspace root: .venv/bin/python .agents/tasks/task-cleaning-notebook/dev_run.py [last_cell_id]
"""
import importlib.util
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("builder", os.path.join(HERE, "build_cleaning_notebook.py"))
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)

import matplotlib
matplotlib.use("Agg")

os.chdir(os.path.join(builder.ROOT, "notebooks"))
ns = {"display": lambda x: print(x.to_string() if hasattr(x, "to_string") else x)}
stop = sys.argv[1] if len(sys.argv) > 1 else None
for kind, payload in builder.CELLS:
    if kind != "code":
        continue
    cell_id, _, source, _ = payload
    t = time.time()
    print(f"\n######## {cell_id}")
    exec(compile(source, cell_id, "exec"), ns)
    print(f"[{time.time() - t:.1f}s]")
    if cell_id == stop:
        break
if len(sys.argv) > 2:
    exec(open(sys.argv[2], encoding="utf-8").read(), ns)
