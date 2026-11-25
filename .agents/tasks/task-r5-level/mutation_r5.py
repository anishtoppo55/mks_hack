"""Mutation check: make group_features read one month past the origin and confirm the section 11 leakage test fails.

Execs the builder's code cells in one namespace with a patched group_trend source (the builder file is not changed).
Skips cold_start (it writes a file) and stops after test_leakage. Run from workspace root.
"""
import importlib.util
import os

import matplotlib
matplotlib.use("Agg")

HERE = os.path.join(os.getcwd(), ".agents", "tasks", "task-features-notebook")
spec = importlib.util.spec_from_file_location("builder", os.path.join(HERE, "build_features_notebook.py"))
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)
OLD = "ys = group_totals(Y, GT_H[g], o - 23, o)"
NEW = "ys = group_totals(Y, GT_H[g], o - 22, o + 1)"
os.chdir(os.path.join(builder.ROOT, "notebooks"))
ns = {"display": lambda x: None}
for kind, payload in builder.CELLS:
    if kind != "code":
        continue
    cid, _, s, _ = payload
    if cid in ("cold_start", "assemble_charts"):
        continue
    if cid == "group_trend":
        assert OLD in s
        s = s.replace(OLD, NEW)
    if cid == "assemble":
        s = s.split("\nt0 = time.time()")[0]
    for bad in ["to_csv(", "to_parquet(", "savefig("]:
        assert bad not in s, (cid, bad)
    try:
        exec(compile(s, cid, "exec"), ns)
    except AssertionError as e:
        assert cid == "test_leakage", f"unexpected failure in {cid}: {e}"
        print("MUTATION CAUGHT by test_leakage:", e)
        break
    if cid == "test_leakage":
        raise SystemExit("MUTATION NOT CAUGHT")
