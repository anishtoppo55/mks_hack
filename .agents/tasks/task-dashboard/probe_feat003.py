"""Scratch probe: render every new page with AppTest and print exceptions, metrics and element counts."""
import sys
import time

from streamlit.testing.v1 import AppTest

APP = str(__import__("pathlib").Path(__file__).resolve().parents[3] / "dashboard" / "app.py")
PAGES = ["views/macro_lags.py", "views/stockouts.py", "views/what_if.py", "views/procurement.py",
         "views/lifecycle.py", "views/exceptions.py", "views/downloads.py"]
fam = sys.argv[1] if len(sys.argv) > 1 else None

at = AppTest.from_file(APP, default_timeout=120)
at.run()
if fam and fam.startswith("sku:"):
    at.sidebar.multiselect(key="f_skus").select(fam[4:]).run()
elif fam:
    at.sidebar.multiselect(key="f_families").select(fam).run()
for p in PAGES:
    t = time.time()
    at.switch_page(p).run()
    print(p, f"{time.time() - t:.1f}s", "EXC:", [e.value for e in at.exception][:1])
    print("  title", [x.value for x in at.title], "metrics", [(m.label, m.value) for m in at.metric])
    print("  charts", len(at.get("plotly_chart")), "downloads", len(at.get("download_button")),
          "info", [i.value for i in at.info][:2], "warn", len(at.warning))
