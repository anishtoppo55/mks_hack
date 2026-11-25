"""Extra script for dev_run.py (second argument) in a run with DEV_EXTRA_PARAMS set: the parameters must reach every fit.

Runs inside the dev_run namespace. Checks the merged parameters, the boosters of the holdout and final fits and the run settings.
"""
import json as _json

_want = dict(EXTRA_PARAMS)
assert _want, "run this with DEV_EXTRA_PARAMS set"
for _k, _v in _want.items():
    assert gbm_params(OBJ)[_k] == _v, ("gbm_params", _k)
    assert GBM_CONFIG["params"][_k] == _v, ("GBM_CONFIG", _k)
    assert booster_ho.params[_k] == _v, ("holdout booster", _k, booster_ho.params.get(_k))
    assert booster_final.params[_k] == _v, ("final booster", _k, booster_final.params.get(_k))
_st = _json.load(open(RUN_DIR + "settings.json"))
assert _st["options"]["EXTRA_PARAMS"] == _want and all(_st["chosen"]["lgb_params"][_k] == _v for _k, _v in _want.items())
assert FINAL_FIT["lgb_objective"] == _want.get("objective", FINAL_FIT["lgb_objective"])
print("EXTRA_PARAMS OK:", _want, "| objective label", OBJ, "| booster objective", booster_final.params.get("objective"))
