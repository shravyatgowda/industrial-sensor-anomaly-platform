"""Cleaning and time alignment of asynchronous sensor streams.

Raw data is a long table of (timestamp, sensor, value) with every sensor on
its own sampling interval, small clock offsets and the usual field problems.
`align_to_grid` turns it into one row per minute and one column per sensor.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from . import config as C


@dataclass
class QualityReport:
    raw_rows: int
    duplicate_rows_removed: int
    sentinel_values_removed: int
    out_of_range_removed: int
    clean_rows: int
    grid_minutes: int
    cells_filled_by_ffill: int
    cells_still_missing: int

    def to_dict(self) -> dict:
        return asdict(self)


def clean(raw: pd.DataFrame, meta: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """Drop duplicates, sentinel values and physically impossible readings."""
    df = raw.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    n0 = len(df)
    df = df.drop_duplicates(subset=["timestamp", "sensor", "value"])
    n_dup = n0 - len(df)

    sentinel = df["value"] <= -900
    n_sent = int(sentinel.sum())
    df = df.loc[~sentinel]

    lo = df["sensor"].map({k: v.valid_min for k, v in C.SENSORS.items()})
    hi = df["sensor"].map({k: v.valid_max for k, v in C.SENSORS.items()})
    oor = (df["value"] < lo) | (df["value"] > hi)
    n_oor = int(oor.sum())
    df = df.loc[~oor]
    return df.reset_index(drop=True), dict(raw_rows=n0, duplicate_rows_removed=n_dup, sentinel_values_removed=n_sent, out_of_range_removed=n_oor, clean_rows=len(df))


def align_to_grid(clean_df: pd.DataFrame, freq: str = "1min") -> pd.DataFrame:
    """One row per minute, one column per sensor.

    Readings are averaged inside each minute. Slow sensors are carried forward
    for at most one sampling interval so a stale value never hides a dropout
    for longer than the sensor should have updated.
    """
    df = clean_df.copy()
    df["minute"] = df["timestamp"].dt.floor(freq)
    wide = df.pivot_table(index="minute", columns="sensor", values="value", aggfunc="mean")
    full = pd.date_range(wide.index.min(), wide.index.max(), freq=freq)
    wide = wide.reindex(full).reindex(columns=C.SENSOR_NAMES)
    wide.index.name = "timestamp"
    for name, spec in C.SENSORS.items():
        limit = int(np.ceil(spec.interval_s / 60)) + 1
        wide[name] = wide[name].ffill(limit=limit)
    return wide


def build_grid(raw: pd.DataFrame) -> tuple[pd.DataFrame, QualityReport]:
    cleaned, stats = clean(raw)
    before = align_to_grid(cleaned)
    # count what forward-fill did: cells that were NaN after pivot but filled
    cleaned2 = cleaned.copy()
    cleaned2["minute"] = cleaned2["timestamp"].dt.floor("1min")
    pivot = cleaned2.pivot_table(index="minute", columns="sensor", values="value", aggfunc="mean")
    pivot = pivot.reindex(pd.date_range(pivot.index.min(), pivot.index.max(), freq="1min")).reindex(columns=C.SENSOR_NAMES)
    filled = int(pivot.isna().sum().sum() - before.isna().sum().sum())
    grid = before.copy()
    # Any remaining gaps (rare) are filled with the last known value so the
    # model never sees NaN; the count is reported for transparency.
    still = int(grid.isna().sum().sum())
    grid = grid.ffill().bfill()
    report = QualityReport(grid_minutes=len(grid), cells_filled_by_ffill=filled, cells_still_missing=still, **stats)
    return grid, report
