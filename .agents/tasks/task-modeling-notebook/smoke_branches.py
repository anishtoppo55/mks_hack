"""Extra script for dev_run.py (second argument): re-run sections 9 to 14 with the non-default branches switched on.

Covers the uplift swap of the test rows, the Chassis & Structural ICE trend factor, a blend and a flat method per class,
the forced taper and Orion factors, a forced cold-start base, QUANTILE_FIT = "all", the widened rule-row bands and the
run log / publish step of section 15 (same RUN_ID, so its log line is replaced). Numbers are not meaningful.
Runs inside the dev_run namespace, so all writes still go to DEV_OUT.
"""
import importlib.util as _ilu
import os as _os

_spec = _ilu.spec_from_file_location("builder_b", _os.path.join(_os.environ["DEV_HERE"], "build_modeling_notebook.py"))
_b = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_b)
_src = {p[0]: p[2] for k, p in _b.CELLS if k == "code"}
_order = [p[0] for k, p in _b.CELLS if k == "code"]
GBM_CONFIG = {**GBM_CONFIG, "uplift": True, "trend_chassis_ice": 24}
CLASS_METHOD = {"intermittent": "f_blend_intermittent", "lumpy": "f_tsb"}
PRED_TAPER_FACTOR, ORION_FACTOR, COLD_BASE, QUANTILE_FIT = 0.6, 0.5, "base_family_norm", "all"
for _cid in _order[_order.index("final_fit"):]:
    print(f"\n######## branches: {_cid}")
    exec(compile(_src[_cid], _cid, "exec"), globals())
assert COLD_BASE_USED == "base_family_norm" and ORION_FACTOR_USED == 0.5 and TAPER_USED == 0.6
assert {"predecessor taper", "Orion NA shutdown"} <= {a["rule"] for a in ADJUSTMENTS}
assert {"cold start", "predecessor taper", "Orion NA shutdown"} <= set(QWIDEN) and "taper rule" in QWIDEN["predecessor taper"]["source"]
print("BRANCHES OK")
