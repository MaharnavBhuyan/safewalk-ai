"""
Maps cell-level risk onto every street segment of the walking graph.
Run from project root after train.py:  python ml/score_edges.py
"""
import os

import joblib
import numpy as np
import osmnx as ox
import pandas as pd

from config import (CELL_RISK_PATH, CENTER, DIST, EDGE_RISK_PATH, GRAPH_PATH, MODEL_PATH)

CELL = joblib.load(MODEL_PATH)["cell"]
cr = pd.read_parquet(CELL_RISK_PATH)
default = float(cr["risk"].quantile(0.10))        # cells with almost no incident history

table = {}
for r in cr.itertuples():
    table.setdefault((r.lat_c, r.lon_c), [default] * 4)[int(r.bucket)] = float(r.risk)

if os.path.exists(GRAPH_PATH):
    G = ox.load_graphml(GRAPH_PATH)
else:
    print("Downloading walking network from OpenStreetMap (one-off)...")
    G = ox.graph_from_point(CENTER, dist=DIST, network_type="walk")
    os.makedirs(os.path.dirname(GRAPH_PATH), exist_ok=True)
    ox.save_graphml(G, GRAPH_PATH)
D = ox.convert.to_digraph(G, weight="length")

rows = []
for u, v, d in D.edges(data=True):
    lat = (D.nodes[u]["y"] + D.nodes[v]["y"]) / 2
    lon = (D.nodes[u]["x"] + D.nodes[v]["x"]) / 2
    key = (int(np.floor(lat / CELL)), int(np.floor(lon / CELL)))
    r = table.get(key, [default] * 4)
    rows.append({"u": int(u), "v": int(v), "length": float(d["length"]), "lat": lat, "lon": lon,
                 "r0": r[0], "r1": r[1], "r2": r[2], "r3": r[3]})

os.makedirs("data/processed", exist_ok=True)
pd.DataFrame(rows).to_parquet(EDGE_RISK_PATH)
print(f"Scored {len(rows)} street segments")
