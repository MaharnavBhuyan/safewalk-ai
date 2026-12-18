"""Run after the pipeline (demo or real):  pytest -q"""
from fastapi.testclient import TestClient

from backend.main import G, app, parse_chat, parse_hour

client = TestClient(app)


def far_points():
    nodes = sorted(G.nodes(data=True), key=lambda n: n[1]["y"] + n[1]["x"])
    a, b = nodes[len(nodes) // 10][1], nodes[-len(nodes) // 10][1]
    return {"lat": a["y"], "lon": a["x"]}, {"lat": b["y"], "lon": b["x"]}


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_route_is_valid_and_safer():
    o, d = far_points()
    r = client.post("/api/route", json={"origin": o, "destination": d, "hour": 23})
    assert r.status_code == 200
    j = r.json()
    assert j["safest"]["distance_km"] >= j["shortest"]["distance_km"] - 1e-6   # shortest is minimal in length
    assert j["safest"]["risk_score"] <= j["shortest"]["risk_score"] + 1e-9     # safest is minimal in risk cost
    assert j["safest"]["label"] in {"Safe", "Moderate", "Risky"}
    assert len(j["safest"]["coords"]) > 2


def test_route_outside_area_rejected():
    o, d = far_points()
    r = client.post("/api/route", json={"origin": {"lat": 10, "lon": 10}, "destination": d, "hour": 12})
    assert r.status_code == 400


def test_heatmap_risk_and_model_info():
    h = client.get("/api/heatmap", params={"hour": 2}).json()
    assert h["points"] and all(0 <= p[2] <= 1 for p in h["points"])
    o, _ = far_points()
    assert 0 <= client.get("/api/risk", params={**o, "hour": 2}).json()["safety_score"] <= 100
    assert client.get("/api/model-info").status_code == 200


def test_reports_and_trip_sharing():
    o, d = far_points()
    assert client.post("/api/report", json={**o, "category": "poor_lighting", "note": "dark alley"}).status_code == 200
    assert client.post("/api/report", json={**o, "category": "bogus"}).status_code == 400
    assert any(x["category"] == "poor_lighting" for x in client.get("/api/reports").json())
    route = client.post("/api/route", json={"origin": o, "destination": d, "hour": 22}).json()
    tid = client.post("/api/trip", json={"route": route}).json()["id"]
    assert client.get(f"/api/trip/{tid}").json()["hour"] == 22
    assert client.get("/api/trip/doesnotexist").status_code == 404


def test_chat_parsing():
    assert parse_hour("11pm", 0) == 23 and parse_hour("12am", 5) == 0 and parse_hour("noon", 0) == 12
    p = parse_chat("Safest route from Millennium Park to Union Station at 11pm?", 10)
    assert (p["intent"], p["a"], p["b"], p["hour"]) == ("route", "Millennium Park", "Union Station", 23)
    p = parse_chat("is Grant Park safe tonight", 10)
    assert (p["intent"], p["place"], p["hour"]) == ("risk", "grant park", 22)
    assert parse_chat("hello", 7)["intent"] == "help"
    assert client.post("/api/chat", json={"message": "hello", "hour": 7}).json()["route"] is None
