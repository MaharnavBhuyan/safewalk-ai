"""
Creates SYNTHETIC incident data and a synthetic street grid so the whole pipeline can
be tested without downloads. Numbers produced from this data are NOT real results.
"""
import os
import sys

import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
from config import CSV_PATH, GRAPH_PATH  # noqa: E402

rng = np.random.default_rng(7)
S, N, W, E = 41.83, 41.93, -87.69, -87.57

# ---- incidents: hotspots that peak at night + uniform background ----
n = 400_000
centers = np.column_stack([rng.uniform(S, N, 14), rng.uniform(W, E, 14)])
strength = rng.uniform(0.5, 2.0, 14)
hot = rng.random(n) < 0.7
which = rng.choice(14, n, p=strength / strength.sum())
lat = np.where(hot, centers[which, 0] + rng.normal(0, 0.004, n), rng.uniform(S, N, n))
lon = np.where(hot, centers[which, 1] + rng.normal(0, 0.005, n), rng.uniform(W, E, n))
hour_p = np.array([5, 4, 3, 2, 1, 1, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 8, 7, 6], float)
hours = rng.choice(24, n, p=hour_p / hour_p.sum())
days = rng.integers(0, 365 * 7 + 330, n)
dates = pd.Timestamp("2019-01-01") + pd.to_timedelta(days, "D") + pd.to_timedelta(hours, "h") \
        + pd.to_timedelta(rng.integers(0, 3600, n), "s")
os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
pd.DataFrame({"Date": dates.strftime("%m/%d/%Y %I:%M:%S %p"), "Latitude": lat, "Longitude": lon}) \
    .to_csv(CSV_PATH, index=False)
print(f"Wrote {n:,} synthetic incidents to {CSV_PATH}")

# ---- street grid (~130 m blocks) with a few random gaps ----
rows, cols = 84, 78
lats, lons = np.linspace(S, N, rows), np.linspace(W, E, cols)
G = nx.MultiDiGraph(crs="epsg:4326")
nid = lambda r, c: r * cols + c + 1  # noqa: E731
for r in range(rows):
    for c in range(cols):
        G.add_node(nid(r, c), y=float(lats[r]), x=float(lons[c]), street_count=4)
for r in range(rows):
    for c in range(cols):
        for r2, c2 in ((r + 1, c), (r, c + 1)):
            if r2 < rows and c2 < cols and rng.random() > 0.07:
                a, b = nid(r, c), nid(r2, c2)
                length = float(ox.distance.great_circle(lats[r], lons[c], lats[r2], lons[c2]))
                for u, v in ((a, b), (b, a)):
                    G.add_edge(u, v, 0, length=length, highway="residential", oneway=False)
big = max(nx.strongly_connected_components(G), key=len)
G = G.subgraph(big).copy()
os.makedirs(os.path.dirname(GRAPH_PATH), exist_ok=True)
ox.save_graphml(G, GRAPH_PATH)
print(f"Wrote synthetic graph with {G.number_of_nodes()} nodes to {GRAPH_PATH}")
