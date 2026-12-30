# Industrial Sensor Anomaly Detection and Live Monitoring

An end-to-end predictive-maintenance demo: messy multi-sensor time series go in, a validated anomaly model
and a live React dashboard come out.

**Everything here runs on simulated data.** There is no client or plant data in this repository. The
numbers below show that the pipeline works, not how it would perform on a real pump.

![Dashboard](docs/dashboard.png)

## What it does
- Simulates 10 days of telemetry from one pump: 12 sensors on 30 s to 5 min clocks, 10 run-to-failure events
  (bearing, hydraulic, motor), plus dropouts, duplicates, sentinel values and glitches.
- Cleans and aligns the streams to a 1-minute grid, builds causal rolling features, and trains three
  detectors: a vibration rule baseline, Isolation Forest, and Random Forest.
- Serves scores with FastAPI (validated `POST /predict`, `GET /alerts`, `WS /ws/stream`) and stores alerts
  with SQLAlchemy (SQLite by default, PostgreSQL through `DATABASE_URL`).
- Shows a live replay of the test days in a React + TypeScript dashboard.

## Results (held-out test days 7-10, 4 fault events)
| Model | Precision | Recall | F1 | False-alarm rate | Events caught | Median lead (min) |
|---|---|---|---|---|---|---|
| Rule baseline (vibration) | 0.79 | 0.64 | 0.71 | 2.0% | 3/4 | 123 |
| Isolation Forest | 0.70 | 0.51 | 0.59 | 2.6% | 4/4 | 42 |
| Random Forest | 0.82 | 1.00 | 0.90 | 2.5% | 4/4 | 114 |

Thresholds were tuned on validation days for at most 2% false alarms, then frozen. The test period has only
4 faults, so event recall moves in 25% steps. Full tables: `output/results_summary.md`, `output/metrics.json`.
API latency: median 23.5 ms, p95 41.8 ms for `/predict` (single client, localhost, 1 CPU;
`output/api_benchmark.json`).

## Project layout
```
src/sensor_anomaly/   data generation, cleaning, features, labels, models, API
dashboard/            React + TypeScript (Vite) live monitor
data/raw/             simulated readings, sensor metadata, maintenance log
data/processed/       aligned 1-minute grid, labels, feature sample
models/               trained Isolation Forest and Random Forest (joblib)
output/               metrics, figures, test-period scores, API benchmark
tests/                14 pytest tests (cleaning, features, labels, models, API)
docs/                 methodology and dashboard screenshot
scripts/              API latency benchmark
```

## Run it
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
export PYTHONPATH=src            # Windows PowerShell: $env:PYTHONPATH="src"
python -m sensor_anomaly.pipeline   # regenerate data, retrain, write output/ (about 10 s)
pytest -q
uvicorn sensor_anomaly.api.main:app --port 8000
```
In a second terminal:
```bash
cd dashboard && npm install && npm run dev    # http://localhost:5173
```
PostgreSQL: `docker compose up --build` starts the API with a Postgres container. The Postgres path was not
exercised in the environment where this repo was built (tests use SQLite), so check it on your machine.

## Honest limitations
- Simulated data: the fault signatures are ones I wrote, so detection is easier than on real equipment.
- The Random Forest scores near-perfectly (test ROC-AUC 1.0) because the simulated fault signatures are strong. Real equipment would not be this clean.
- Four test faults is a small sample. Treat the metrics as a sanity check, not a benchmark.
- Feature importance reflects how the simulator couples signals (oil and suction pressure react to
  hydraulic faults); it is not a claim about real pumps.
- Replay speed and latency numbers come from a local single-CPU run, not a production deployment.

## License
MIT. See `LICENSE`.
