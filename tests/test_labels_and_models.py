import json

import joblib

from sensor_anomaly import config as C
from sensor_anomaly import labels, modeling


def test_labels_consistent_with_log(grid):
    ev = labels.load_events()
    lab = labels.label_minutes(grid.index, ev)
    for e in ev.itertuples():
        inside = lab.loc[(lab.index >= e.onset) & (lab.index < e.breach)]
        assert inside["anomaly"].sum() > 0
        assert inside["anomaly"].iloc[0] == 0  # early ramp is not yet labelled
        assert lab.loc[(lab.index >= e.breach) & (lab.index < e.restart), "downtime"].all()


def test_splits_do_not_overlap(grid):
    s = labels.split_masks(grid.index)
    assert not (s["train"] & s["val"]).any() and not (s["val"] & s["test"]).any()
    assert (s["train"] | s["val"] | s["test"]).all()


def test_debounce_requires_consecutive_minutes():
    import numpy as np
    import pandas as pd

    idx = pd.date_range("2025-01-01", periods=10, freq="1min")
    flag = np.array([1, 1, 0, 1, 1, 1, 1, 0, 0, 1], dtype=bool)
    assert modeling.alert_episodes(flag, idx, k=3) == [idx[5]]


def test_saved_models_and_metrics_exist():
    for k in ("random_forest", "isolation_forest"):
        b = joblib.load(C.MODELS_DIR / f"{k}.joblib")
        assert b.threshold != 0.0
    m = json.loads((C.OUTPUT_DIR / "metrics.json").read_text())
    assert m["models"]["random_forest"]["test_point_metrics"]["recall"] > 0.5
