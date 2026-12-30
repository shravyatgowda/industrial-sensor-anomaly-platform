"""Scoring helpers shared by /predict and the WebSocket stream."""
from __future__ import annotations

from collections import deque

import joblib
import numpy as np
import pandas as pd

from .. import config as C
from ..features import compute_features
from ..modeling import ModelBundle


def load_bundles() -> dict[str, ModelBundle]:
    return {k: joblib.load(C.MODELS_DIR / f"{k}.joblib") for k in ("random_forest", "isolation_forest")}


def top_signal(bundle: ModelBundle, feats_row: pd.DataFrame, reference: pd.Series) -> str:
    """Sensor whose rolling mean is furthest from its normal level (z-score)."""
    cols = [f"{s}_mean{C.ROLL_SHORT}" for s in C.SENSOR_NAMES]
    z = ((feats_row[cols].iloc[-1] - reference["mean"][cols]) / (reference["std"][cols] + 1e-9)).abs()
    return str(z.idxmax()).replace(f"_mean{C.ROLL_SHORT}", "")


def score_window(bundle: ModelBundle, window: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    feats = compute_features(window)
    return float(bundle.score(feats.iloc[[-1]])[0]), feats


class StreamScorer:
    """Keeps a rolling buffer of minute readings and scores each new minute."""

    def __init__(self, bundle: ModelBundle, reference: pd.Series | None = None):
        self.bundle = bundle
        self.reference = reference
        self.buf: deque[tuple[pd.Timestamp, dict]] = deque(maxlen=C.BUFFER_MINUTES)
        self._run = 0
        self._active = False

    def push(self, ts: pd.Timestamp, values: dict) -> dict:
        self.buf.append((ts, values))
        frame = pd.DataFrame([v for _, v in self.buf], index=pd.DatetimeIndex([t for t, _ in self.buf]))
        score, feats = score_window(self.bundle, frame)
        flagged = score >= self.bundle.threshold
        self._run = self._run + 1 if flagged else 0
        new_alert = False
        if self._run >= C.DEBOUNCE_MINUTES and not self._active:
            new_alert = self._active = True
        if not flagged:
            self._active = False
        sig = top_signal(self.bundle, feats, self.reference) if (flagged and self.reference is not None) else ""
        return {"timestamp": ts.isoformat(), "score": score, "threshold": self.bundle.threshold, "flagged": bool(flagged), "alert": new_alert, "top_signal": sig, "values": values}


def reference_stats(grid: pd.DataFrame) -> pd.Series:
    """Normal-operation mean/std of the rolling-mean features (running minutes)."""
    feats = compute_features(grid[grid["rpm"] > C.RUNNING_RPM])
    cols = [f"{s}_mean{C.ROLL_SHORT}" for s in C.SENSOR_NAMES]
    return pd.Series({"mean": feats[cols].mean(), "std": feats[cols].std()})
