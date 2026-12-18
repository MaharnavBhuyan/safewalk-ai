"""
SafeWalk AI - risk model.
Predicts whether a ~500 m grid cell has high incident risk in a 6-hour time
bucket next week, using only past data (no leakage), with a temporal test split.
Run from project root:  python ml/train.py
"""
import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

from config import (BBOX, CELL, CELL_RISK_PATH, CSV_PATH, METRICS_PATH, MODEL_PATH)

FROM_YEAR = 2018
MIN_CRIMES = 50       # drop nearly-empty cells
THRESH = 2            # "high risk" = >= THRESH incidents in cell/bucket/week
FEATS = ["lag1", "roll4", "roll12", "roll52", "hist_mean",
         "bucket", "month", "lat_c", "lon_c"]


def parse_dates(s: pd.Series) -> pd.Series:
    for fmt in ("%m/%d/%Y %I:%M:%S %p", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return pd.to_datetime(s, format=fmt)
        except (ValueError, TypeError):
            continue
    return pd.to_datetime(s, format="mixed")


def load_incidents() -> pd.DataFrame:
    header = pd.read_csv(CSV_PATH, nrows=0).columns
    pick = {c.lower(): c for c in header}
    cols = [pick["date"], pick["latitude"], pick["longitude"]]
    south, north, west, east = BBOX
    parts = []
    for ch in pd.read_csv(CSV_PATH, usecols=cols, chunksize=500_000):
        ch.columns = ["Date", "Latitude", "Longitude"]
        ch = ch.dropna()
        ch = ch[ch["Latitude"].between(south, north) & ch["Longitude"].between(west, east)]
        if ch.empty:
            continue
        ch = ch.assign(Date=parse_dates(ch["Date"]))
        parts.append(ch[ch["Date"].dt.year >= FROM_YEAR])
    return pd.concat(parts, ignore_index=True)


def clean_date_range(df: pd.DataFrame) -> pd.DataFrame:
    """Drop future-dated rows and the incomplete weeks at either end of the data.

    Stray future dates or a partly filled last week would make the test window
    contain (almost) no incidents, which breaks the evaluation.
    """
    df = df[df["Date"] <= pd.Timestamp.now()]
    wk = df["Date"].dt.to_period("W").dt.start_time
    counts = wk.value_counts().sort_index()
    full = counts[counts >= 0.5 * counts.median()]
    return df[(wk >= full.index.min()) & (wk <= full.index.max())]


def main():
    df = load_incidents()
    print(f"Loaded {len(df):,} incidents ({df['Date'].min().date()} -> {df['Date'].max().date()})")
    df = clean_date_range(df)
    print(f"After cleaning: {len(df):,} incidents ({df['Date'].min().date()} -> {df['Date'].max().date()})")
    print("Incidents per year:", df["Date"].dt.year.value_counts().sort_index().to_dict())
    df["bucket"] = df["Date"].dt.hour // 6        # 0 night, 1 morning, 2 afternoon, 3 evening
    df["lat_c"] = np.floor(df["Latitude"] / CELL).astype(int)
    df["lon_c"] = np.floor(df["Longitude"] / CELL).astype(int)
    df["week"] = df["Date"].dt.to_period("W").dt.start_time

    agg = (df.groupby(["lat_c", "lon_c", "bucket", "week"]).size().rename("n").reset_index())
    tot = agg.groupby(["lat_c", "lon_c"])["n"].sum()
    keep = tot[tot >= MIN_CRIMES].index
    agg = agg.set_index(["lat_c", "lon_c"]).loc[keep].reset_index()

    # Full panel: every cell x bucket x week, including zero-incident weeks + 1 future week
    weeks = pd.date_range(agg["week"].min(), agg["week"].max() + pd.Timedelta(weeks=1), freq="W-MON")
    cells = agg[["lat_c", "lon_c"]].drop_duplicates()
    grid = (cells.merge(pd.DataFrame({"bucket": range(4)}), how="cross")
                 .merge(pd.DataFrame({"week": weeks}), how="cross"))
    panel = grid.merge(agg, how="left", on=["lat_c", "lon_c", "bucket", "week"])
    panel["n"] = panel["n"].fillna(0)
    panel = panel.sort_values(["lat_c", "lon_c", "bucket", "week"]).reset_index(drop=True)

    # Features use only past information (shift(1) before any window)
    g = panel.groupby(["lat_c", "lon_c", "bucket"])["n"]
    panel["lag1"] = g.shift(1)
    for w in (4, 12, 52):
        panel[f"roll{w}"] = g.transform(lambda s, w=w: s.shift(1).rolling(w).mean())
    panel["hist_mean"] = g.transform(lambda s: s.shift(1).expanding().mean())
    panel["month"] = panel["week"].dt.month
    panel["y"] = (panel["n"] >= THRESH).astype(int)

    # Temporal split: last 52 known weeks are the test set
    last_known = weeks[-2]
    test_start = last_known - pd.Timedelta(weeks=52)
    d = panel[panel["week"] <= last_known].dropna(subset=FEATS)
    train, test = d[d["week"] <= test_start], d[d["week"] > test_start]

    if train["y"].nunique() < 2 or test["y"].nunique() < 2:
        raise SystemExit(
            "Train or test set has only one class "
            f"(train positives: {int(train['y'].sum())}, test positives: {int(test['y'].sum())}).\n"
            "Check the date range and incidents-per-year printed above: the data may be incomplete "
            "(for example a partial download). Re-run scripts/download_data.py or use the manual CSV.")

    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.08, max_depth=8,
        class_weight="balanced", random_state=42)
    model.fit(train[FEATS], train["y"])

    p = model.predict_proba(test[FEATS])[:, 1]
    pred = (p >= 0.5).astype(int)
    pr, base = average_precision_score(test["y"], p), average_precision_score(test["y"], test["roll12"])
    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "incidents_used": int(len(df)),
        "data_range": [str(df["Date"].min().date()), str(df["Date"].max().date())],
        "test_weeks": [str(test["week"].min().date()), str(test["week"].max().date())],
        "n_train": int(len(train)), "n_test": int(len(test)),
        "positive_rate": round(float(test["y"].mean()), 4),
        "pr_auc": round(float(pr), 4),
        "baseline_pr_auc": round(float(base), 4),
        "roc_auc": round(float(roc_auc_score(test["y"], p)), 4),
        "precision": round(float(precision_score(test["y"], pred)), 4),
        "recall": round(float(recall_score(test["y"], pred)), 4),
        "f1": round(float(f1_score(test["y"], pred)), 4),
        "grid_cell_deg": CELL, "high_risk_threshold": THRESH, "features": FEATS,
    }
    sample = test.sample(min(20000, len(test)), random_state=0)
    imp = permutation_importance(model, sample[FEATS], sample["y"], scoring="average_precision",
                                 n_repeats=3, random_state=0)
    metrics["feature_importance"] = {f: round(float(v), 4) for f, v in
                                     sorted(zip(FEATS, imp.importances_mean), key=lambda x: -x[1])}
    for k, v in metrics.items():
        print(f"{k}: {v}")

    os.makedirs("ml/models", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    model.fit(d[FEATS], d["y"])                   # refit on all known data for production
    joblib.dump({"model": model, "feats": FEATS, "cell": CELL}, MODEL_PATH)

    nxt = panel[panel["week"] == weeks[-1]].dropna(subset=FEATS).copy()
    nxt["risk"] = model.predict_proba(nxt[FEATS])[:, 1]
    nxt["lat"] = (nxt["lat_c"] + 0.5) * CELL
    nxt["lon"] = (nxt["lon_c"] + 0.5) * CELL
    nxt[["lat_c", "lon_c", "lat", "lon", "bucket", "risk"]].to_parquet(CELL_RISK_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print("Saved model, cell_risk.parquet and metrics.json")


if __name__ == "__main__":
    main()