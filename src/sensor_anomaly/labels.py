"""Ground-truth labels derived from the maintenance log."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def load_events(path=None) -> pd.DataFrame:
    path = path or C.DATA_RAW / "maintenance_log.csv"
    return pd.read_csv(path, parse_dates=["onset", "breach", "restart"])


def label_minutes(index: pd.DatetimeIndex, events: pd.DataFrame) -> pd.DataFrame:
    """Per-minute labels.

    anomaly   1 once fault severity >= LABEL_SEVERITY, until the breach.
    downtime  1 while the machine is stopped for repair (breach -> restart).
    event_id  id of the fault the minute belongs to (0 = none).
    """
    anomaly = np.zeros(len(index), dtype=int)
    downtime = np.zeros(len(index), dtype=int)
    event_id = np.zeros(len(index), dtype=int)
    for ev in events.itertuples():
        dur = (ev.breach - ev.onset).total_seconds()
        # severity = magnitude * progress**RAMP_EXPONENT >= LABEL_SEVERITY
        p_label = min(1.0, (C.LABEL_SEVERITY / ev.magnitude) ** (1.0 / C.RAMP_EXPONENT))
        start = ev.onset + pd.Timedelta(seconds=p_label * dur)
        m = (index >= start) & (index < ev.breach)
        anomaly[m] = 1
        event_id[(index >= ev.onset) & (index < ev.breach)] = ev.event_id
        downtime[(index >= ev.breach) & (index < ev.restart)] = 1
    return pd.DataFrame({"anomaly": anomaly, "downtime": downtime, "event_id": event_id}, index=index)


def split_masks(index: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    day = (index - C.START) / pd.Timedelta(days=1)
    day = np.asarray(day)
    return {
        "train": day < C.TRAIN_END_DAY,
        "val": (day >= C.TRAIN_END_DAY) & (day < C.VAL_END_DAY),
        "test": day >= C.VAL_END_DAY,
    }
