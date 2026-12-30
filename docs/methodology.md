# Methodology

## Data (simulated)
`python -m sensor_anomaly.data_generation` writes 10 days of telemetry from one simulated pump with
12 sensors sampled every 30 s to 5 min on their own clocks (random per-sensor clock offset and jitter).
Ten run-to-failure events (bearing, hydraulic, motor) are injected. Each fault ramps up from `onset`
to `breach`; the pump is then stopped for 90 minutes. Fault times are spread across the day so a model
cannot learn "faults happen at 04:48".

Raw data problems added on purpose: 1.5% random dropouts, 0.2% duplicated rows, 0.1% sentinel values (-999),
occasional glitch spikes on the vibration and motor-current sensors, a coarse-resolution valve sensor, and a
small clock offset per sensor. The cleaning code removes or fills them and reports counts in `output/metrics.json`.

## Pipeline
1. `preprocessing.py`: de-duplicate, drop sentinel and out-of-range readings, resample to a 1-minute grid,
   forward-fill short gaps.
2. `features.py`: causal rolling features (15-min mean/std, 30-min slope) plus three physics-style ratios.
   Causal means the same function scores training data and a live rolling buffer.
3. `labels.py`: a minute is "anomalous" once fault severity reaches 0.15, and stays so until the breach.
4. `modeling.py`: rule baseline (rolling vibration), Isolation Forest (trained on normal minutes only),
   Random Forest (supervised). Thresholds are tuned on the validation days for <= 2% false alarms.
5. Chronological split: days 0-5 train (4 faults), 5-7 validation (2), 7-10 test (4).

## Metrics
- Point metrics: per-minute precision, recall, F1, false-alarm rate, PR-AUC.
- Event metrics: a fault counts as caught if an alert (3 consecutive minutes above threshold) fires between
  the label start and the breach. Lead time is the minutes between the alert and the breach.

## Limits
- The test period contains only 4 faults, so event recall moves in steps of 25%.
- The data is simulated, so scores say the pipeline works, not how it would do on a real plant.
- Feature importance mirrors how the simulator couples signals (for example oil and suction pressure
  respond to hydraulic faults); it is not a statement about real pumps.
