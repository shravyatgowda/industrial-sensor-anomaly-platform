"""Shared configuration and constants.

Everything that more than one module needs lives here so the data generator,
the labelling code, the feature pipeline and the API cannot drift apart.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "output"
FIGURES_DIR = OUTPUT_DIR / "figures"

SEED = 42
START = pd.Timestamp("2025-03-03 00:00:00")
DAYS = 10

# Degradation ramps from onset (severity 0) to breach (severity = magnitude) as
# severity = magnitude * progress ** RAMP_EXPONENT. A minute counts as "anomalous" once
# severity reaches LABEL_SEVERITY, i.e. once the fault is clearly visible.
RAMP_EXPONENT = 1.5
LABEL_SEVERITY = 0.15
OFF_MINUTES = 90  # machine is stopped for repair after a breach
RUNNING_RPM = 100.0  # rpm above this means the machine is running

# Train / validation / test boundaries (days from START), chronological.
TRAIN_END_DAY = 5.0
VAL_END_DAY = 7.0


@dataclass(frozen=True)
class SensorSpec:
    name: str
    interval_s: int
    unit: str
    valid_min: float
    valid_max: float


SENSORS: dict[str, SensorSpec] = {
    s.name: s
    for s in [
        SensorSpec("motor_current", 30, "A", 0.0, 120.0),
        SensorSpec("power_kw", 30, "kW", 0.0, 90.0),
        SensorSpec("vibration_rms", 30, "mm/s", 0.0, 25.0),
        SensorSpec("bearing_temp", 60, "degC", -10.0, 160.0),
        SensorSpec("motor_temp", 60, "degC", -10.0, 180.0),
        SensorSpec("discharge_pressure", 60, "bar", -0.5, 20.0),
        SensorSpec("flow_rate", 60, "m3/h", 0.0, 400.0),
        SensorSpec("suction_pressure", 120, "bar", -0.5, 10.0),
        SensorSpec("oil_pressure", 120, "bar", 0.0, 10.0),
        SensorSpec("rpm", 120, "rpm", 0.0, 3000.0),
        SensorSpec("valve_position", 300, "%", 0.0, 100.0),
        SensorSpec("ambient_temp", 300, "degC", -20.0, 60.0),
    ]
}
SENSOR_NAMES = list(SENSORS)

# Rolling-feature windows, in minutes. The API keeps BUFFER_MINUTES of history.
ROLL_SHORT = 15
SLOPE_WINDOW = 30
BUFFER_MINUTES = 60
DEBOUNCE_MINUTES = 3  # consecutive minutes above threshold before alerting
