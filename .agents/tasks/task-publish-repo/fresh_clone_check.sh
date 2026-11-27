#!/usr/bin/env bash
# Fresh-clone deploy check: clone main, build a venv only from dashboard/requirements.txt (+pytest),
# run the dashboard tests and the Streamlit server from the clone root, then the workspace fast suite.
# Run from the workspace root: bash .agents/tasks/task-publish-repo/fresh_clone_check.sh
set -u
WS=$(pwd)
OUT="$WS/.agents/tasks/task-publish-repo/fresh_clone_check.txt"
exec > >(tee "$OUT") 2>&1
unset CELERIS_DASHBOARD_ROOT
# The dev shell sources ROS 2 (PYTHONPATH points at /opt/ros/humble), whose pytest plugins break a clean venv.
# Streamlit Community Cloud has no such path, so run the check without it and without user site-packages.
if [ -n "${PYTHONPATH:-}" ]; then echo "== environment: PYTHONPATH was set (ROS); unset for this check"; fi
unset PYTHONPATH
export PYTHONNOUSERSITE=1

echo "== clone (HEAD $(git rev-parse --short HEAD))"
rm -rf _fresh_clone_check && git clone -q --branch main --single-branch . _fresh_clone_check/repo || exit 1
cd _fresh_clone_check/repo
echo "branches in clone: $(git branch -a --format='%(refname:short)' | tr '\n' ' ')"
echo "commit in clone: $(git log --oneline -1)"

echo "== ignored files absent from clone"
for p in venv .venv data/processed/features_train.parquet data/processed/features_pc_uplift.parquet; do
  if [ -e "$p" ]; then echo "PRESENT (unexpected): $p"; else echo "absent: $p"; fi
done
echo "outputs/runs/*/backtest_predictions.parquet in clone: $(ls outputs/runs/*/backtest_predictions.parquet 2>/dev/null | wc -l)"
echo "tracked files: $(git ls-files | wc -l), clone size without .git: $(du -sh --exclude=.git . | cut -f1)"

echo "== required dashboard files (dashboard/data.py FILES minus OPTIONAL)"
python3 - <<'EOF'
import ast, pathlib
src = pathlib.Path("dashboard/data.py").read_text()
tree = ast.parse(src)
vals = {}
for node in tree.body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        if node.targets[0].id in ("FILES", "OPTIONAL"):
            vals[node.targets[0].id] = ast.literal_eval(node.value)
missing = []
for key, rel in vals["FILES"].items():
    ok = pathlib.Path(rel).exists()
    tag = "optional" if key in vals["OPTIONAL"] else "required"
    print(f"{'ok     ' if ok else 'MISSING'} {tag:8} {rel}")
    if not ok and key not in vals["OPTIONAL"]:
        missing.append(rel)
print("required missing:", missing or "none")
EOF

echo "== venv from dashboard/requirements.txt only"
python3.10 -m venv ../venv || exit 1
../venv/bin/pip install -q --disable-pip-version-check -r dashboard/requirements.txt pytest 2>&1 | grep -v -i "cache" || true
../venv/bin/pip freeze --disable-pip-version-check | grep -i -E '^(streamlit|plotly|pandas|pyarrow|numpy|pytest)=='

echo "== dashboard tests in the clone (fresh venv)"
../venv/bin/python -m pytest -q -m dashboard -p no:cacheprovider tests/test_dashboard_data.py tests/test_dashboard_app.py 2>&1 | tail -5

echo "== streamlit server from the clone root"
../venv/bin/streamlit run dashboard/app.py --server.headless true --server.port 8599 > ../streamlit.log 2>&1 &
PID=$!
health=""
for i in $(seq 1 60); do
  health=$(curl -s http://localhost:8599/_stcore/health || true)
  [ "$health" = "ok" ] && break
  sleep 1
done
echo "/_stcore/health after ${i}s: '$health'"
echo "GET / HTTP status: $(curl -s -o /dev/null -w '%{http_code}' http://localhost:8599/)"
kill $PID; wait $PID 2>/dev/null
echo "streamlit log (URL lines dropped, they hold the machine's addresses):"; grep -v "URL" ../streamlit.log | sed 's/^/  /'

echo "== workspace fast suite in the clone (workspace .venv)"
"$WS/.venv/bin/python" -m pytest -q -p no:cacheprovider 2>&1 | tail -5

cd "$WS"
rm -rf _fresh_clone_check
echo "== cleanup: _fresh_clone_check exists after rm: $([ -e _fresh_clone_check ] && echo yes || echo no)"
