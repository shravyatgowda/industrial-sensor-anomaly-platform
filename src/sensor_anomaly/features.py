"""Causal feature engineering.

Every feature uses only the current minute and the past, so the same function
can score a historical frame (training) or a rolling buffer (live API) and
give identical values for the last row.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

RATIO_FEATURES = ["specific_power", "current_per_flow", "pressure_per_rpm"]


def feature_names() -> list[str]:
    names = list(C.SENSOR_NAMES)
    for s in C.SENSOR_NAMES:
        names += [f"{s}_mean{C.ROLL_SHORT}", f"{s}_std{C.ROLL_SHORT}", f"{s}_slope{C.SLOPE_WINDOW}"]
    return names + RATIO_FEATURES + ["running"]


def compute_features(grid: pd.DataFrame) -> pd.DataFrame:
    """grid: minute x sensor frame (cleaned). Returns the feature frame."""
    g = grid[C.SENSOR_NAMES].astype(float)
    out = {s: g[s] for s in C.SENSOR_NAMES}
    for s in C.SENSOR_NAMES:
        roll = g[s].rolling(C.ROLL_SHORT, min_periods=1)
        out[f"{s}_mean{C.ROLL_SHORT}"] = roll.mean()
        out[f"{s}_std{C.ROLL_SHORT}"] = roll.std().fillna(0.0)
        # trailing change over SLOPE_WINDOW minutes, per minute
        out[f"{s}_slope{C.SLOPE_WINDOW}"] = (g[s] - g[s].shift(C.SLOPE_WINDOW - 1).fillna(g[s].iloc[0])) / (C.SLOPE_WINDOW - 1)
    eps = 1e-6
    out["specific_power"] = g["power_kw"] / (g["flow_rate"] + 5.0)
    out["current_per_flow"] = g["motor_current"] / (g["flow_rate"] + 5.0)
    out["pressure_per_rpm"] = g["discharge_pressure"] / (g["rpm"] + 50.0 + eps)
    out["running"] = (g["rpm"] > C.RUNNING_RPM).astype(float)
    feats = pd.DataFrame(out, index=g.index)
    return feats[feature_names()]
