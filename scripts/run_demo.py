"""One command demo on synthetic data (no downloads): python scripts/run_demo.py"""
import os
import subprocess
import sys

env = dict(os.environ, SAFEWALK_GRAPH="data/graphs/demo.graphml",
           SAFEWALK_CSV="data/raw/demo_crimes.csv", SAFEWALK_DB="data/demo.db")
py = sys.executable
for cmd in ([py, "scripts/make_synthetic.py"], [py, "ml/train.py"], [py, "ml/score_edges.py"]):
    subprocess.run(cmd, check=True, env=env)
print("\nDemo ready: http://127.0.0.1:8000  (synthetic data, for testing only)\n")
subprocess.run([py, "-m", "uvicorn", "backend.main:app", "--port", "8000"], env=env)
