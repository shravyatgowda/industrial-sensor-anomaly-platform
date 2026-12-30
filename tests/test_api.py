import pandas as pd
import pytest
from fastapi.testclient import TestClient

from sensor_anomaly import config as C
from sensor_anomaly.api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _window(grid, start, n=45):
    part = grid.iloc[start : start + n]
    return [{"timestamp": t.isoformat(), "values": {k: float(v) for k, v in r.items()}} for t, r in part.iterrows()]


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_normal_vs_degraded(client, grid):
    normal = client.post("/predict", json={"window": _window(grid, 100)}).json()
    assert normal["is_anomaly"] is False
    ev = pd.read_csv(C.DATA_RAW / "maintenance_log.csv", parse_dates=["onset", "breach"]).iloc[9]  # test-period bearing fault
    breach_idx = int((ev.breach - C.START) / pd.Timedelta(minutes=1))
    bad = client.post("/predict", json={"window": _window(grid, breach_idx - 45)})
    assert bad.status_code == 200 and bad.json()["is_anomaly"] is True
    assert bad.json()["score"] > normal["score"]


def test_predict_rejects_bad_input(client, grid):
    w = _window(grid, 100)
    w[-1]["values"]["rpm"] = 99999  # outside valid range
    assert client.post("/predict", json={"window": w}).status_code == 422
    w = _window(grid, 100)
    del w[0]["values"]["flow_rate"]
    assert client.post("/predict", json={"window": w}).status_code == 422
    assert client.post("/predict", json={"window": _window(grid, 100, n=5)}).status_code == 422
    assert client.post("/predict", json={"window": _window(grid, 100)[::-1]}).status_code == 422
    assert client.post("/predict", json={"window": _window(grid, 100), "model": "nope"}).status_code == 422


def test_websocket_stream_and_alert_persistence(client):
    # Start a few minutes before the first test-period fault's alert zone.
    ev = pd.read_csv(C.DATA_RAW / "maintenance_log.csv", parse_dates=["onset"]).iloc[6]
    start = int((ev.onset - C.START) / pd.Timedelta(minutes=1)) - int(C.VAL_END_DAY * 1440) + 20
    got, alerts = 0, 0
    with client.websocket_connect(f"/ws/stream?speed=600&start={start}") as ws:
        for _ in range(140):
            msg = ws.receive_json()
            got += 1
            alerts += int(msg["alert"])
            assert {"timestamp", "score", "flagged", "latency_ms"} <= msg.keys()
    assert got == 140 and alerts >= 1
    saved = client.get("/alerts").json()
    assert len(saved) >= 1 and saved[0]["model"] == "random_forest"
