"""Measure /predict latency against a running server.

Usage:  uvicorn sensor_anomaly.api.main:app --app-dir src &
        python scripts/benchmark_api.py --n 300
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", default=str(ROOT / "output" / "api_benchmark.json"))
    a = ap.parse_args()
    grid = pd.read_csv(ROOT / "data/processed/aligned_minutes.csv", index_col=0, parse_dates=True)
    payloads = []
    for i in range(a.n):
        s = 7200 + i * 7
        part = grid.iloc[s : s + 45]
        payloads.append({"window": [{"timestamp": t.isoformat(), "values": {k: float(v) for k, v in r.items()}} for t, r in part.iterrows()]})
    lat = []
    with httpx.Client(base_url=a.url, timeout=10) as c:
        for p in payloads[:10]:
            c.post("/predict", json=p)  # warm-up
        for p in payloads:
            t0 = time.perf_counter()
            r = c.post("/predict", json=p)
            lat.append((time.perf_counter() - t0) * 1000)
            r.raise_for_status()
    lat.sort()
    res = {"requests": a.n, "median_ms": round(statistics.median(lat), 1), "p95_ms": round(lat[int(0.95 * len(lat)) - 1], 1), "max_ms": round(lat[-1], 1),
           "note": "single client, localhost, 45-minute window per request, 1 CPU container"}
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
