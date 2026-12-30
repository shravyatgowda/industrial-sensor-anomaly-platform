"""Synthetic pump-station sensor data generator.

The data is SIMULATED (see README). A physics-flavoured latent model drives
12 sensors that are sampled asynchronously (30 s to 5 min), with jitter,
clock offsets, dropouts, glitches, sentinel values and duplicate rows so that
the cleaning and alignment code has real work to do. Run-to-failure events
with three different fault signatures are injected on a fixed schedule.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from . import config as C

GRID_S = 10  # latent simulation step in seconds


@dataclass(frozen=True)
class FaultEvent:
    event_id: int
    fault_type: str  # bearing | hydraulic | motor
    onset_day: float
    duration_min: int
    magnitude: float


# Fixed schedule: 4 train events, 2 validation events, 4 test events.
# Onsets are spread across the clock on purpose: if every fault began at the same
# time of day, models could learn time-of-day (via ambient temperature) instead of fault signs.
EVENT_SCHEDULE = [
    FaultEvent(1, "bearing", 1.55, 150, 1.0),
    FaultEvent(2, "hydraulic", 2.85, 140, 0.9),
    FaultEvent(3, "motor", 3.12, 160, 1.1),
    FaultEvent(4, "bearing", 4.62, 150, 0.85),
    FaultEvent(5, "hydraulic", 5.35, 150, 1.0),
    FaultEvent(6, "motor", 6.75, 145, 0.95),
    FaultEvent(7, "bearing", 7.45, 155, 0.9),
    FaultEvent(8, "hydraulic", 8.15, 150, 1.05),
    FaultEvent(9, "motor", 8.88, 140, 0.8),
    FaultEvent(10, "bearing", 9.40, 150, 1.0),
]

# How strongly each fault type pushes each latent signal (per unit severity).
FAULT_EFFECT = {
    "bearing": {"vib": 4.2, "btemp": 30.0, "cur": 3.0, "flow": -0.02, "dp": -0.1, "mtemp": 4.0},
    "hydraulic": {"vib": 0.7, "btemp": 4.0, "cur": 2.0, "flow": -0.20, "dp": -1.0, "mtemp": 2.0},
    "motor": {"vib": 0.3, "btemp": 6.0, "cur": 9.0, "flow": -0.04, "dp": -0.2, "mtemp": 20.0},
}


def _first_order(x: np.ndarray, tau_s: float) -> np.ndarray:
    alpha = 1.0 - np.exp(-GRID_S / tau_s)
    return lfilter([alpha], [1.0, -(1.0 - alpha)], x, zi=[(1.0 - alpha) * x[0]])[0]


def _build_latent(rng: np.random.Generator) -> tuple[pd.DatetimeIndex, dict[str, np.ndarray], pd.DataFrame]:
    n = C.DAYS * 86400 // GRID_S
    t = np.arange(n) * GRID_S
    hours = t / 3600.0

    # Load: daily cycle plus piecewise-constant set-point changes.
    load = 0.74 + 0.10 * np.sin(2 * np.pi * (hours - 8) / 24)
    cursor = 0
    while cursor < n:
        seg = int(rng.uniform(3, 8) * 3600 / GRID_S)
        load[cursor : cursor + seg] += rng.uniform(-0.09, 0.09)
        cursor += seg
    # Normal process surges: short load increases that raise current, flow and
    # vibration together. They are NOT faults and act as false-alarm bait.
    for _ in range(8):
        i = int(rng.uniform(0, n - 3600 // GRID_S))
        load[i : i + int(rng.uniform(20, 45) * 60 / GRID_S)] += 0.22
    load = np.clip(_first_order(load, 300), 0.45, 1.0)

    ambient = 28 + 6 * np.sin(2 * np.pi * (hours - 9) / 24) + _first_order(rng.normal(0, 0.4, n), 3600)

    sev = np.zeros(n)
    run = np.ones(n)
    fault_masks: dict[str, np.ndarray] = {k: np.zeros(n) for k in FAULT_EFFECT}
    log_rows = []
    for ev in EVENT_SCHEDULE:
        i0 = int(ev.onset_day * 86400 / GRID_S)
        i1 = i0 + ev.duration_min * 60 // GRID_S
        prog = np.linspace(0.0, 1.0, i1 - i0, endpoint=False)
        s = (prog**C.RAMP_EXPONENT) * ev.magnitude
        sev[i0:i1] = s
        fault_masks[ev.fault_type][i0:i1] = 1.0
        off_end = i1 + C.OFF_MINUTES * 60 // GRID_S
        run[i1:off_end] = 0.0
        onset = C.START + pd.Timedelta(seconds=i0 * GRID_S)
        breach = C.START + pd.Timedelta(seconds=i1 * GRID_S)
        log_rows.append(
            dict(
                event_id=ev.event_id,
                fault_type=ev.fault_type,
                onset=onset,
                breach=breach,
                restart=breach + pd.Timedelta(minutes=C.OFF_MINUTES),
                magnitude=ev.magnitude,
            )
        )
    # Soft restart: ramp load up over 10 minutes after each stop.
    run_s = _first_order(run, 240)
    run_bin = (run > 0.5).astype(float)
    load_eff = load * run_s

    fx = {key: sum(FAULT_EFFECT[f][key] * fault_masks[f] * sev for f in FAULT_EFFECT) for key in FAULT_EFFECT["bearing"]}
    startup = np.clip(run_bin - run_s, 0, 1)  # positive while restarting

    lat: dict[str, np.ndarray] = {}
    lat["ambient_temp"] = ambient
    lat["flow_rate"] = 230 * load_eff * (1 + fx["flow"])
    lat["discharge_pressure"] = run_s * (6.0 + 1.6 * load) + fx["dp"] * run_s + 0.25 * (1 - run_s)
    lat["suction_pressure"] = run_s * (1.25 - 0.12 * load - 0.10 * sev) + 0.3 * (1 - run_s)
    lat["motor_current"] = run_s * (9.0 + 40.0 * load + fx["cur"]) + 0.4 + 14 * startup
    lat["power_kw"] = run_s * (5.0 + 26.0 * load + 0.55 * fx["cur"]) + 0.3
    lat["rpm"] = run_s * (1490 - 22 * load - 18 * sev) + 0.0
    lat["valve_position"] = np.clip(run_s * (50 + 35 * load), 0, 100)
    lat["oil_pressure"] = run_s * (3.6 - 0.35 * load - 0.5 * sev) + 0.2 * (1 - run_s)
    vib_raw = run_s * (1.1 + 1.7 * load + fx["vib"]) + 0.15 + 1.4 * startup
    lat["vibration_rms"] = vib_raw
    lat["motor_temp"] = ambient + _first_order(run_s * (26 + 22 * load + fx["mtemp"]), 900)
    lat["bearing_temp"] = ambient + _first_order(run_s * (22 + 14 * load + fx["btemp"]), 600)

    idx = pd.date_range(C.START, periods=n, freq=f"{GRID_S}s")
    return idx, lat, pd.DataFrame(log_rows)


NOISE_SD = {
    "motor_current": 0.9, "power_kw": 0.7, "vibration_rms": 0.35, "bearing_temp": 0.7,
    "motor_temp": 0.8, "discharge_pressure": 0.07, "flow_rate": 4.0, "suction_pressure": 0.03,
    "oil_pressure": 0.04, "rpm": 4.0, "valve_position": 1.5, "ambient_temp": 0.3,
}


def generate(seed: int = C.SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (raw_long_readings, maintenance_log, sensor_metadata)."""
    rng = np.random.default_rng(seed)
    idx, latent, log = _build_latent(rng)
    t_grid = np.arange(len(idx)) * GRID_S
    total_s = C.DAYS * 86400

    frames = []
    for name, spec in C.SENSORS.items():
        offset = rng.uniform(-3, 3)  # per-sensor clock offset
        ts = np.arange(0, total_s, spec.interval_s) + rng.uniform(-2, 2, total_s // spec.interval_s) + offset
        ts = np.clip(ts, 0, total_s - 1)
        val = np.interp(ts, t_grid, latent[name]) + rng.normal(0, NOISE_SD[name], len(ts))
        if name in ("vibration_rms", "motor_current"):  # transient glitches
            g = rng.random(len(ts)) < 0.0008
            val[g] += rng.choice([-1, 1], g.sum()) * rng.uniform(3, 5, g.sum()) * NOISE_SD[name] * 4
        if name == "valve_position":
            val = np.round(val)  # coarse resolution
        frames.append(pd.DataFrame({"timestamp": C.START + pd.to_timedelta(ts, unit="s"), "sensor": name, "value": val}))
    raw = pd.concat(frames, ignore_index=True)

    # Realistic data-quality problems.
    raw = raw.loc[rng.random(len(raw)) > 0.015].copy()  # 1.5% dropouts
    bad = rng.random(len(raw)) < 0.001
    raw.loc[bad, "value"] = -999.0  # sentinel values
    dups = raw.sample(frac=0.002, random_state=seed)
    raw = pd.concat([raw, dups], ignore_index=True)
    raw = raw.sort_values("timestamp", kind="stable").reset_index(drop=True)
    raw["timestamp"] = raw["timestamp"].dt.round("ms")
    raw["value"] = raw["value"].round(4)

    meta = pd.DataFrame(
        [dict(sensor=s.name, sample_interval_s=s.interval_s, unit=s.unit, valid_min=s.valid_min, valid_max=s.valid_max) for s in C.SENSORS.values()]
    )
    return raw, log, meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args()
    raw, log, meta = generate(args.seed)
    C.DATA_RAW.mkdir(parents=True, exist_ok=True)
    raw.to_csv(C.DATA_RAW / "sensor_readings.csv", index=False)
    log.to_csv(C.DATA_RAW / "maintenance_log.csv", index=False)
    meta.to_csv(C.DATA_RAW / "sensor_metadata.csv", index=False)
    print(f"wrote {len(raw):,} raw readings from {raw.sensor.nunique()} sensors, {len(log)} fault events")


if __name__ == "__main__":
    main()
