"""SafeWalk AI API. Run from project root:  uvicorn backend.main:app --reload"""
import json
import os
import re
import secrets
import sqlite3
import time
from collections import Counter, defaultdict, deque
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent


def _path(env: str, default: str) -> Path:
    p = Path(os.environ.get(env, default))
    return p if p.is_absolute() else ROOT / p


GRAPH_PATH = _path("SAFEWALK_GRAPH", "data/graphs/chicago.graphml")
DB_PATH = _path("SAFEWALK_DB", "data/safewalk.db")
EDGE_RISK = ROOT / "data/processed/edge_risk.parquet"
METRICS = ROOT / "data/processed/metrics.json"

BUCKETS = ["Night (00-06)", "Morning (06-12)", "Afternoon (12-18)", "Evening (18-24)"]
LAMBDA = 5.0                 # risk penalty vs distance
CLIP = 1.5                   # cap on risk relative to the 95th percentile
WALK_KMH = 5.0
RATE_LIMIT = int(os.environ.get("SAFEWALK_RATE_LIMIT", "120"))   # requests / minute / IP
REPORT_DAYS = 30
CATEGORIES = {"poor_lighting", "harassment", "unsafe_crossing", "isolated_area", "other"}

app = FastAPI(title="SafeWalk AI", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ---------------------------------------------------------------- data
G = ox.convert.to_digraph(ox.load_graphml(GRAPH_PATH), weight="length")
ER = pd.read_parquet(EDGE_RISK)
SCALE, Q50, Q75 = {}, {}, {}
for _b in range(4):
    _c = f"r{_b}"
    nx.set_edge_attributes(
        G, {(int(u), int(v)): float(r) for u, v, r in zip(ER.u, ER.v, ER[_c])}, f"risk{_b}")
    SCALE[_b] = float(np.percentile(ER[_c], 95)) or 1.0
    Q50[_b], Q75[_b] = float(ER[_c].quantile(0.50)), float(ER[_c].quantile(0.75))
LATS = [d["y"] for _, d in G.nodes(data=True)]
LONS = [d["x"] for _, d in G.nodes(data=True)]
BOUNDS = {"south": min(LATS), "north": max(LATS), "west": min(LONS), "east": max(LONS)}
MODEL_INFO = json.loads(METRICS.read_text()) if METRICS.exists() else {}


# ---------------------------------------------------------------- database (SQLite)
def sql(query: str, args=(), fetch=False):
    with closing(sqlite3.connect(DB_PATH)) as c:
        c.row_factory = sqlite3.Row
        cur = c.execute(query, args)
        rows = cur.fetchall() if fetch else None
        c.commit()
        return rows


DB_PATH.parent.mkdir(parents=True, exist_ok=True)
sql("""CREATE TABLE IF NOT EXISTS reports(
        id INTEGER PRIMARY KEY AUTOINCREMENT, lat REAL, lon REAL,
        category TEXT, note TEXT, created_at TEXT)""")
sql("CREATE TABLE IF NOT EXISTS trips(id TEXT PRIMARY KEY, payload TEXT, created_at TEXT)")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- rate limiting
HITS: dict = defaultdict(deque)


@app.middleware("http")
async def rate_limiter(request: Request, call_next):
    if request.url.path.startswith("/api/"):
        ip = request.client.host if request.client else "unknown"
        t, q = time.time(), HITS[ip]
        while q and t - q[0] > 60:
            q.popleft()
        if len(q) >= RATE_LIMIT:
            return JSONResponse({"detail": "Too many requests. Try again in a minute."}, status_code=429)
        q.append(t)
    return await call_next(request)


# ---------------------------------------------------------------- models
class Point(BaseModel):
    lat: float
    lon: float


class RouteRequest(BaseModel):
    origin: Point
    destination: Point
    hour: int = Field(22, ge=0, le=23)


class ReportIn(BaseModel):
    lat: float
    lon: float
    category: str
    note: str = Field("", max_length=200)


class ChatIn(BaseModel):
    message: str = Field(..., min_length=1, max_length=300)
    hour: int = Field(22, ge=0, le=23)


class TripIn(BaseModel):
    route: dict


# ---------------------------------------------------------------- core logic
def snap(p: Point) -> int:
    node, dist = ox.distance.nearest_nodes(G, p.lon, p.lat, return_dist=True)
    if dist > 500:
        raise HTTPException(400, "That point is outside the covered area. Pick a spot inside the map boundary.")
    return int(node)


def report_bumps() -> Counter:
    """Recent community reports -> count per nearest street node."""
    since = (datetime.now(timezone.utc) - timedelta(days=REPORT_DAYS)).isoformat(timespec="seconds")
    rows = sql("SELECT lat, lon FROM reports WHERE created_at >= ? ORDER BY id DESC LIMIT 1000",
               (since,), fetch=True)
    if not rows:
        return Counter()
    nodes = ox.distance.nearest_nodes(G, [r["lon"] for r in rows], [r["lat"] for r in rows])
    return Counter(int(n) for n in np.atleast_1d(nodes))


def eff_risk(u, v, e, b, bumps) -> float:
    r = e.get(f"risk{b}", 0.0) + min(bumps.get(u, 0) + bumps.get(v, 0), 4) * 0.15 * SCALE[b]
    return min(r, CLIP * SCALE[b])


def solve(o, d, b, lam, bumps):
    s = SCALE[b]
    return nx.dijkstra_path(
        G, o, d, weight=lambda u, v, e: e["length"] * (1 + lam * eff_risk(u, v, e, b, bumps) / s))


def label_for(mean_risk, b):
    return "Safe" if mean_risk <= Q50[b] else "Moderate" if mean_risk <= Q75[b] else "Risky"


def summarise(path, b, bumps):
    L, R = [], []
    for u, v in zip(path[:-1], path[1:]):
        e = G[u][v]
        L.append(e["length"])
        R.append(eff_risk(u, v, e, b, bumps))
    L, R = np.array(L), np.array(R)
    dist = float(L.sum()) or 1.0
    mean_risk = float((L * R).sum() / dist)
    s = SCALE[b]
    return {
        "distance_km": round(dist / 1000, 2),
        "eta_min": round(dist / 1000 / WALK_KMH * 60),
        "risk_score": round(mean_risk, 5),
        "safety_score": round(100 * (1 - min(mean_risk / s, 1.0))),
        "high_risk_share_pct": round(100 * float(L[R / s >= 0.7].sum() / dist)),
        "label": label_for(mean_risk, b),
        "coords": [[G.nodes[n]["y"], G.nodes[n]["x"]] for n in path],
    }


def plan(origin: Point, destination: Point, hour: int) -> dict:
    b = hour // 6
    o, d = snap(origin), snap(destination)
    if o == d:
        raise HTTPException(400, "Start and destination are too close together.")
    bumps = report_bumps()
    try:
        short, safe = solve(o, d, b, 0.0, bumps), solve(o, d, b, LAMBDA, bumps)
    except nx.NetworkXNoPath:
        raise HTTPException(404, "No walkable path found between these points.")
    s, f = summarise(short, b, bumps), summarise(safe, b, bumps)
    extra = round(100 * (f["distance_km"] - s["distance_km"]) / (s["distance_km"] or 1), 1)
    drop = round(100 * (s["risk_score"] - f["risk_score"]) / (s["risk_score"] or 1), 1)
    drop = max(drop, 0.0)
    if short == safe:
        why = f"For {BUCKETS[b]} the shortest route is already the safest option."
    else:
        why = (f"For {BUCKETS[b]} the safest route avoids street segments with higher predicted incident "
               f"risk and recent community reports. It is {extra}% longer and cuts average risk by {drop}%.")
    return {"hour": hour, "time_bucket": BUCKETS[b], "shortest": s, "safest": f,
            "comparison": {"extra_distance_pct": extra, "risk_reduction_pct": drop},
            "explanation": why}


def area_risk(p: Point, hour: int) -> dict:
    b = hour // 6
    n = snap(p)
    bumps = report_bumps()
    vals = [eff_risk(n, v, G[n][v], b, bumps) for v in G.successors(n)]
    vals += [eff_risk(u, n, G[u][n], b, bumps) for u in G.predecessors(n)]
    m = float(np.mean(vals)) if vals else 0.0
    return {"time_bucket": BUCKETS[b], "risk_score": round(m, 5),
            "safety_score": round(100 * (1 - min(m / SCALE[b], 1.0))), "label": label_for(m, b),
            "recent_reports_nearby": int(bumps.get(n, 0))}


# ---------------------------------------------------------------- chatbot (rule based, no API key)
WORD_HOURS = {"tonight": 22, "late night": 23, "night": 22, "morning": 8, "afternoon": 15, "evening": 19}
TIME_AT = re.compile(r"\s(?:at|around|by|after)\s+(noon|midnight|\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\s*$", re.I)


def parse_hour(txt: str, default: int) -> int:
    t = txt.strip().lower()
    if t == "noon":
        return 12
    if t == "midnight":
        return 0
    m = re.match(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$", t)
    if not m:
        return default
    h, ap = int(m.group(1)), m.group(3)
    if ap == "pm" and h < 12:
        h += 12
    if ap == "am" and h == 12:
        h = 0
    return h if 0 <= h < 24 else default


def parse_chat(message: str, default_hour: int) -> dict:
    text, hour = message.strip().strip("?.! "), default_hour
    m = TIME_AT.search(text)
    if m:
        hour, text = parse_hour(m.group(1), default_hour), text[:m.start()]
    else:
        for word, h in WORD_HOURS.items():
            if re.search(rf"\b{word}\b", text, re.I):
                hour, text = h, re.sub(rf"\b(?:this\s+|at\s+)?{word}\b", "", text, flags=re.I)
                break
    text = text.strip(" ?.!")
    low = text.lower()
    m = re.search(r"\bfrom\s+(.+?)\s+to\s+(.+)$", text, re.I)
    if m:
        return {"intent": "route", "a": m.group(1).strip(), "b": m.group(2).strip(), "hour": hour}
    m = re.match(r"^(?:is|are)\s+(?:it\s+)?(.+?)\s+(?:safe|dangerous|risky|unsafe)(?:\s+to\s+walk.*)?$", low)
    if m:
        return {"intent": "risk", "place": m.group(1).strip(), "hour": hour}
    return {"intent": "help", "hour": hour}


def fmt_hour(h: int) -> str:
    return f"{(h % 12) or 12} {'AM' if h < 12 else 'PM'}"


async def geocode_one(q: str):
    query = q if "chicago" in q.lower() else f"{q}, Chicago, IL"
    pad = 0.01
    box = f"{BOUNDS['west'] - pad},{BOUNDS['north'] + pad},{BOUNDS['east'] + pad},{BOUNDS['south'] - pad}"
    try:
        async with httpx.AsyncClient(timeout=10, headers={"User-Agent": "safewalk-ai/2.0"}) as c:
            r = await c.get("https://nominatim.openstreetmap.org/search",
                            params={"q": query, "format": "json", "limit": 1, "viewbox": box, "bounded": 1})
        hit = r.json()
    except Exception:
        return None
    return {"name": hit[0]["display_name"].split(",")[0], "lat": float(hit[0]["lat"]),
            "lon": float(hit[0]["lon"])} if hit else None


# ---------------------------------------------------------------- endpoints
@app.get("/health")
def health():
    return {"status": "ok", "nodes": G.number_of_nodes(), "edges": G.number_of_edges()}


@app.get("/api/bounds")
def bounds():
    return BOUNDS


@app.get("/api/model-info")
def model_info():
    return MODEL_INFO or {"detail": "Run ml/train.py to generate model metrics."}


@app.post("/api/route")
def route(req: RouteRequest):
    return plan(req.origin, req.destination, req.hour)


@app.get("/api/risk")
def risk(lat: float, lon: float, hour: int = 22):
    return area_risk(Point(lat=lat, lon=lon), min(max(hour, 0), 23))


@app.get("/api/heatmap")
def heatmap(hour: int = 22, max_points: int = 5000):
    b = min(max(hour, 0), 23) // 6
    step = max(1, len(ER) // max_points)
    sub = ER.iloc[::step]
    inten = np.clip(sub[f"r{b}"].to_numpy() / SCALE[b], 0, 1)
    return {"time_bucket": BUCKETS[b],
            "points": [[round(a, 5), round(o, 5), round(float(i), 3)]
                       for a, o, i in zip(sub.lat, sub.lon, inten)]}


@app.get("/api/geocode")
async def geocode(q: str):
    pad = 0.01
    box = f"{BOUNDS['west'] - pad},{BOUNDS['north'] + pad},{BOUNDS['east'] + pad},{BOUNDS['south'] - pad}"
    async with httpx.AsyncClient(timeout=10, headers={"User-Agent": "safewalk-ai/2.0"}) as c:
        r = await c.get("https://nominatim.openstreetmap.org/search",
                        params={"q": q if "chicago" in q.lower() else f"{q}, Chicago, IL",
                                "format": "json", "limit": 5, "viewbox": box, "bounded": 1})
    return [{"name": x["display_name"], "lat": float(x["lat"]), "lon": float(x["lon"])} for x in r.json()]


@app.post("/api/report")
def add_report(r: ReportIn):
    if r.category not in CATEGORIES:
        raise HTTPException(400, f"category must be one of {sorted(CATEGORIES)}")
    snap(Point(lat=r.lat, lon=r.lon))                       # must be inside the covered area
    note = re.sub(r"[<>]", "", r.note).strip()
    sql("INSERT INTO reports(lat, lon, category, note, created_at) VALUES (?,?,?,?,?)",
        (r.lat, r.lon, r.category, note, now_iso()))
    return {"status": "saved"}


@app.get("/api/reports")
def list_reports():
    since = (datetime.now(timezone.utc) - timedelta(days=REPORT_DAYS)).isoformat(timespec="seconds")
    rows = sql("SELECT lat, lon, category, note, created_at FROM reports WHERE created_at >= ? "
               "ORDER BY id DESC LIMIT 300", (since,), fetch=True)
    return [dict(r) for r in rows]


@app.post("/api/trip")
def create_trip(t: TripIn):
    payload = json.dumps(t.route)
    if len(payload) > 300_000:
        raise HTTPException(413, "Route is too large to share.")
    tid = secrets.token_urlsafe(6)
    sql("INSERT INTO trips(id, payload, created_at) VALUES (?,?,?)", (tid, payload, now_iso()))
    return {"id": tid}


@app.get("/api/trip/{tid}")
def get_trip(tid: str):
    rows = sql("SELECT payload FROM trips WHERE id = ?", (tid,), fetch=True)
    if not rows:
        raise HTTPException(404, "Trip not found.")
    return json.loads(rows[0]["payload"])


@app.post("/api/chat")
async def chat(c: ChatIn):
    p = parse_chat(c.message, c.hour)
    hour = p["hour"]
    if p["intent"] == "route":
        a, b = await geocode_one(p["a"]), await geocode_one(p["b"])
        if not a or not b:
            missing = p["a"] if not a else p["b"]
            return {"reply": f"I couldn't find \"{missing}\" inside the map area. Try a landmark or street name "
                             "in central Chicago.", "route": None}
        data = plan(Point(lat=a["lat"], lon=a["lon"]), Point(lat=b["lat"], lon=b["lon"]), hour)
        s, f, cmp_ = data["shortest"], data["safest"], data["comparison"]
        reply = (f"Safest walk from {a['name']} to {b['name']} at {fmt_hour(hour)}: {f['distance_km']} km, "
                 f"about {f['eta_min']} min, rated {f['label']} (safety score {f['safety_score']}/100). "
                 f"It is {cmp_['extra_distance_pct']}% longer than the shortest route and lowers average risk "
                 f"by {cmp_['risk_reduction_pct']}%.")
        return {"reply": reply, "route": data, "origin": a, "destination": b, "hour": hour}
    if p["intent"] == "risk":
        a = await geocode_one(p["place"])
        if not a:
            return {"reply": f"I couldn't find \"{p['place']}\" inside the map area.", "route": None}
        r = area_risk(Point(lat=a["lat"], lon=a["lon"]), hour)
        reply = (f"Around {a['name']} at {fmt_hour(hour)} the area is rated {r['label']} "
                 f"(safety score {r['safety_score']}/100)")
        reply += (f", with {r['recent_reports_nearby']} recent community report(s) nearby." if
                  r["recent_reports_nearby"] else ".")
        return {"reply": reply, "route": None, "origin": a, "hour": hour}
    return {"reply": "Try: \"safest route from Millennium Park to Union Station at 11pm\" or "
                     "\"is Grant Park safe at 10pm?\"", "route": None}


app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
