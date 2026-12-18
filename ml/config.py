"""Shared settings for the ML pipeline."""
import os

CENTER = (41.8781, -87.6298)          # Chicago Loop
DIST = 6000                           # graph radius in metres
BBOX = (41.80, 41.96, -87.74, -87.52) # south, north, west, east (crime filter)
CELL = 0.005                          # grid size in degrees (~500 m)
GRAPH_PATH = os.environ.get("SAFEWALK_GRAPH", "data/graphs/chicago.graphml")
CSV_PATH = os.environ.get("SAFEWALK_CSV", "data/raw/crimes.csv")
EDGE_RISK_PATH = "data/processed/edge_risk.parquet"
CELL_RISK_PATH = "data/processed/cell_risk.parquet"
METRICS_PATH = "data/processed/metrics.json"
MODEL_PATH = "ml/models/risk_model.joblib"
