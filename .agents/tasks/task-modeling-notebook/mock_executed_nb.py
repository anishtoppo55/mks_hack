"""Test helper for verify_modeling_notebook.py --executed: copy the unexecuted notebook with fake execution counts and 4 image outputs.

Only used to exercise the file checks of --executed mode on a mock workspace built from smoke-run files (never on the real notebook).
Usage: .venv/bin/python mock_executed_nb.py <source.ipynb> <target.ipynb>
"""
import sys

import nbformat

nb = nbformat.read(sys.argv[1], as_version=4)
n = 0
for c in nb.cells:
    if c.cell_type == "code":
        n += 1
        c.execution_count = n
        if n <= 4:
            c.outputs = [nbformat.v4.new_output("display_data", data={"image/png": "iVBORw0KGgo="})]
nbformat.write(nb, sys.argv[2])
print(f"mock executed notebook: {n} code cells -> {sys.argv[2]}")
