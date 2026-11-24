"""Print the text outputs of every code cell in notebooks/04_features.ipynb (for writing Result notes)."""
import json
import sys

nb = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "notebooks/04_features.ipynb"))
code_i = 0
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    print(f"\n######## cell {i} (code #{code_i}) first line: {src.splitlines()[0] if src else ''}")
    code_i += 1
    for o in c.get("outputs", []):
        t = o["output_type"]
        if t == "stream":
            print("".join(o["text"]))
        elif t in ("execute_result", "display_data"):
            d = o.get("data", {})
            if "text/plain" in d:
                print("".join(d["text/plain"]))
            elif "image/png" in d:
                print("[image]")
        elif t == "error":
            print("ERROR:", o["ename"], o["evalue"])
