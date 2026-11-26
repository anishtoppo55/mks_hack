import os, sys
from streamlit.testing.v1 import AppTest
APP = "/media/anish/win/competition/mks3/dashboard/app.py"
os.environ["CELERIS_DASHBOARD_ROOT"] = os.path.abspath(".agents/tasks/task-dashboard/empty_root")
at = AppTest.from_file(APP, default_timeout=60); at.run()
print("empty root exc:", [e.value for e in at.exception], "errors:", [e.value[:90] for e in at.error])
del os.environ["CELERIS_DASHBOARD_ROOT"]
pages = ["views/"+p for p in ["overview_training.py","data_health.py","demand_explorer.py","anomaly_monitor.py","macro_lags.py","stockouts.py","overview_prediction.py","forecast_accuracy.py","what_if.py","procurement.py","lifecycle.py","exceptions.py","downloads.py"]]
for key in ["f_channels", "f_customers", "f_regions"]:
    at = AppTest.from_file(APP, default_timeout=100); at.run()
    opt = at.sidebar.multiselect(key=key).options
    at.sidebar.multiselect(key=key).select(opt[-1]).run()
    bad = []
    for p in pages:
        at.switch_page(p).run()
        if at.exception: bad.append((p, [e.value[:120] for e in at.exception]))
    print(key, opt[-1], "failures:", bad)
