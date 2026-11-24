"""Structural checks for notebooks/audit.ipynb (run from workspace root)."""
import json

nb = json.load(open("notebooks/audit.ipynb"))
cells = nb["cells"]
src = lambda c: "".join(c["source"])

assert nb["metadata"]["kernelspec"]["name"] == "python3"
for i, c in enumerate(cells):
    if c["cell_type"] == "code":
        assert i > 0 and cells[i - 1]["cell_type"] == "markdown", f"cell {i} not preceded by markdown"
        prev = src(cells[i - 1])
        assert "**Purpose:**" in prev and "**Result:**" in prev, f"cell {i} markdown lacks Purpose/Result"
        assert "Pending" not in prev, f"cell {i} result pending"
        assert src(c).strip(), f"cell {i} empty"
        for o in c.get("outputs", []):
            assert o["output_type"] != "error", f"cell {i} has error output"
            if o["output_type"] == "stream" and o["name"] == "stderr":
                print(f"warning: cell {i} stderr: {''.join(o['text'])[:200]}")
    else:
        assert "\u2014" not in src(c) and "\u2013" not in src(c), f"cell {i} has a dash character"

all_code = "\n".join(src(c) for c in cells if c["cell_type"] == "code")
for banned in ["Top_30_Values", "lambda x: train.loc[x.index]", "Blank_Count", "to_parquet"]:
    assert banned not in all_code, banned
print("OK:", len(cells), "cells,", sum(c["cell_type"] == "code" for c in cells), "code cells")
