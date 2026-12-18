---
title: SafeWalk AI
sdk: docker
app_port: 7860
---

# SafeWalk AI

Time-aware safest-route recommendation for pedestrians. A gradient-boosting model predicts incident
risk per ~500 m grid cell and 6-hour time bucket. Risk is mapped onto OpenStreetMap street segments,
and a risk-weighted Dijkstra search returns the **safest** and the **shortest** route side by side.
Everything runs on free tools.

## Features
- Safest vs shortest route with safety score, label (Safe / Moderate / Risky), distance and ETA
- Time-aware: the same trip can change with the hour of day
- Risk heatmap that follows the time slider
- Plain-language assistant: "safest route from A to B at 11pm", "is Grant Park safe at 10pm?"
- Community reports of unsafe spots that feed back into routing (last 30 days)
- Shareable trip links
- Model transparency panel (temporal-split metrics vs a baseline) at `/api/model-info`
- Per-IP rate limiting, automated tests, CI, monthly retraining workflow, Docker deploy

## 1. Quick demo (no downloads, synthetic data)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/run_demo.py
```
Open http://127.0.0.1:8000. The demo uses synthetic data, so its metrics are not real results.
The search box and assistant call OpenStreetMap's Nominatim, so they need internet.

## 2. Real data (Chicago)
```bash
python scripts/download_data.py     # City of Chicago open data -> data/raw/crimes.csv
python ml/train.py                  # prints and saves metrics, trains the model
python ml/score_edges.py            # downloads the street network once, scores every segment
uvicorn backend.main:app --reload   # http://127.0.0.1:8000  (API docs at /docs)
pytest -q                           # run the tests
```
If the download script fails, get "Crimes - 2001 to Present" as CSV from the Chicago Data Portal and save it
as `data/raw/crimes.csv` (only the Date, Latitude and Longitude columns are used).
To cover a different area, edit `CENTER`, `DIST` and `BBOX` in `ml/config.py` (a larger area needs more RAM).
If you ran the demo first, run the real pipeline afterwards: it overwrites the demo scores in `data/processed`.

## 3. Deploy for free
1. Push the repo to GitHub (run `git lfs install` first; large files are tracked in `.gitattributes`).
2. Create a Hugging Face Space with the **Docker** SDK and push the same repo to it.
3. The app listens on port 7860. Reports and shared trips are stored in SQLite under `/tmp`, so they reset
   when the Space restarts. For persistence, swap `sql()` in `backend/main.py` for a free Postgres (Supabase or Neon).
4. `ci.yml` tests every push; `retrain.yml` retrains monthly and commits the new artifacts.

## API
| Method | Path | Purpose |
|---|---|---|
| POST | `/api/route` | `{origin, destination, hour}` returns shortest and safest routes |
| GET | `/api/risk?lat&lon&hour` | area safety score |
| GET | `/api/heatmap?hour` | heatmap points |
| POST | `/api/chat` | `{message, hour}` returns a plain-language answer (and a route) |
| POST, GET | `/api/report`, `/api/reports` | community reports |
| POST, GET | `/api/trip`, `/api/trip/{id}` | share a planned trip |
| GET | `/api/geocode?q` | place search (OpenStreetMap Nominatim) |
| GET | `/api/model-info` | evaluation metrics and feature importance |

## Structure
```
ml/            config.py  train.py  score_edges.py
backend/       main.py                      FastAPI app, routing, assistant, SQLite
frontend/      index.html                   Leaflet map UI
scripts/       download_data.py  make_synthetic.py  run_demo.py
tests/         test_api.py
.github/workflows/  ci.yml  retrain.yml
Dockerfile  requirements.txt
```

## Ethics and limitations
Incident data reflects reporting and policing patterns, not ground truth. Scores are per street segment
and time of day, never labels for neighbourhoods or people. The tool is decision support, not a guarantee of safety.
Community reports are unmoderated in this version.
