"""FastAPI app: validated REST scoring, alert history and a live WebSocket stream."""
from __future__ import annotations

import asyncio
import os
import time
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .. import config as C
from . import db
from .schemas import AlertOut, PredictRequest, PredictResponse
from .scoring import StreamScorer, load_bundles, reference_stats, score_window, top_signal


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundles = load_bundles()
    grid = pd.read_csv(C.DATA_PROCESSED / "aligned_minutes.csv", index_col=0, parse_dates=True)
    app.state.grid = grid
    app.state.reference = reference_stats(grid)
    app.state.engine = db.make_engine()
    app.state.session_factory = db.init_db(app.state.engine)
    yield
    app.state.engine.dispose()


app = FastAPI(title="Industrial Sensor Anomaly API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "models": list(app.state.bundles), "sensors": C.SENSOR_NAMES}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    bundle = app.state.bundles[req.model]
    frame = pd.DataFrame([r.values for r in req.window], index=pd.DatetimeIndex([r.timestamp for r in req.window]))
    score, feats = score_window(bundle, frame)
    flagged = score >= bundle.threshold
    return PredictResponse(
        timestamp=req.window[-1].timestamp,
        model=req.model,
        score=score,
        threshold=bundle.threshold,
        is_anomaly=bool(flagged),
        top_signal=top_signal(bundle, feats, app.state.reference) if flagged else "",
    )


@app.get("/alerts", response_model=list[AlertOut])
def alerts(limit: int = Query(50, ge=1, le=500)):
    return db.recent_alerts(app.state.session_factory, limit)


@app.get("/history")
def history(start: int = Query(0, ge=0), minutes: int = Query(240, ge=1, le=1440)):
    """Slice of the replay data (minute index), for charts on first load."""
    g = app.state.grid
    day0 = int(C.VAL_END_DAY * 1440)
    part = g.iloc[day0 + start : day0 + start + minutes]
    if part.empty:
        raise HTTPException(404, "no data in that range")
    return {"timestamps": [t.isoformat() for t in part.index], "series": {s: part[s].round(3).tolist() for s in C.SENSOR_NAMES}}


@app.websocket("/ws/stream")
async def stream(ws: WebSocket, speed: float = 20.0, start: int = 0, model: str = "random_forest"):
    """Replay the held-out test days as a live feed: `speed` minutes per second."""
    await ws.accept()
    if model not in app.state.bundles or not (0.1 <= speed <= 600):
        await ws.close(code=1008)
        return
    bundle = app.state.bundles[model]
    scorer = StreamScorer(bundle, app.state.reference)
    g = app.state.grid
    day0 = int(C.VAL_END_DAY * 1440)
    rows = g.iloc[max(day0 + start - C.BUFFER_MINUTES, 0) :]
    try:
        for ts, row in rows.iterrows():
            t0 = time.perf_counter()
            msg = scorer.push(ts, {k: float(v) for k, v in row.items()})
            if msg["alert"]:
                db.save_alert(app.state.session_factory, ts=ts.to_pydatetime(), model=model, score=msg["score"], threshold=msg["threshold"], top_signal=msg["top_signal"])
            if ts >= g.index[day0 + start]:
                msg["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                await ws.send_json(msg)
                await asyncio.sleep(max(0.0, 1.0 / speed))
    except WebSocketDisconnect:
        return
    await ws.close()
