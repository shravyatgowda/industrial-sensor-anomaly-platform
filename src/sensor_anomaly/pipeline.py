"""End-to-end training pipeline: raw CSV -> aligned grid -> features -> models -> metrics."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from . import config as C
from . import data_generation, labels, modeling, plots, preprocessing
from .features import RATIO_FEATURES, compute_features, feature_names


def rule_baseline_score(grid: pd.DataFrame) -> pd.Series:
    """Fixed-limit rule a plant might use today: vibration level alone."""
    return grid["vibration_rms"].rolling(C.ROLL_SHORT, min_periods=1).mean()


def run(regenerate: bool = False) -> dict:
    for d in (C.DATA_RAW, C.DATA_PROCESSED, C.MODELS_DIR, C.OUTPUT_DIR, C.FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
    if regenerate or not (C.DATA_RAW / "sensor_readings.csv").exists():
        raw, log, meta = data_generation.generate()
        raw.to_csv(C.DATA_RAW / "sensor_readings.csv", index=False)
        log.to_csv(C.DATA_RAW / "maintenance_log.csv", index=False)
        meta.to_csv(C.DATA_RAW / "sensor_metadata.csv", index=False)

    raw = pd.read_csv(C.DATA_RAW / "sensor_readings.csv", parse_dates=["timestamp"])
    events = labels.load_events()
    grid, report = preprocessing.build_grid(raw)
    lab = labels.label_minutes(grid.index, events)
    feats = compute_features(grid)
    splits = labels.split_masks(grid.index)
    running = feats["running"].to_numpy() > 0

    grid.to_csv(C.DATA_PROCESSED / "aligned_minutes.csv")
    lab.to_csv(C.DATA_PROCESSED / "labels.csv")
    # Full feature matrix is ~12 MB and fully reproducible, so only a sample is committed.
    pd.concat([feats, lab], axis=1).iloc[::10].to_csv(C.DATA_PROCESSED / "features_sample.csv")

    tr, va, te = (splits[k] & ~lab["downtime"].to_numpy().astype(bool) for k in ("train", "val", "test"))
    names = feature_names()
    y = lab["anomaly"].to_numpy()

    # Supervised model.
    rf = modeling.train_random_forest(feats.loc[tr, names], y[tr])
    rf_bundle = modeling.ModelBundle("random_forest", rf, None, names, 0.0)
    rf_score = pd.Series(rf_bundle.score(feats), index=feats.index)
    rf_bundle.threshold = modeling.threshold_for_far(rf_score[va & running].to_numpy(), y[va & running])

    # Unsupervised model trained on normal running minutes only.
    normal = tr & running & (y == 0)
    # Feature subset chosen on validation PR-AUC (see README): rolling means + ratios.
    if_names = [f"{s}_mean{C.ROLL_SHORT}" for s in C.SENSOR_NAMES] + RATIO_FEATURES
    iso, scaler = modeling.train_isolation_forest(feats.loc[normal, if_names])
    if_bundle = modeling.ModelBundle("isolation_forest", iso, scaler, if_names, 0.0)
    if_score = pd.Series(if_bundle.score(feats), index=feats.index)
    if_bundle.threshold = modeling.threshold_for_far(if_score[va & running].to_numpy(), y[va & running])

    # Rule baseline (vibration only).
    base_score = rule_baseline_score(grid)
    base_thr = modeling.threshold_for_far(base_score[va & running].to_numpy(), y[va & running])

    results: dict = {"data_quality": report.to_dict(), "operating_point": f"threshold set on validation data for <= {modeling.TARGET_FAR:.0%} false-alarm rate", "models": {}}
    for label, score, thr in [
        ("rule_baseline_vibration", base_score, base_thr),
        ("isolation_forest", if_score, if_bundle.threshold),
        ("random_forest", rf_score, rf_bundle.threshold),
    ]:
        m = te & running
        results["models"][label] = {
            "threshold": float(thr),
            "test_point_metrics": modeling.point_metrics(y[m], score[m].to_numpy(), thr),
            "test_event_metrics": modeling.event_metrics(score[te], thr, events, lab[te]),
        }

    results["split_sizes_minutes"] = {k: int(v.sum()) for k, v in zip(("train", "val", "test"), (tr, va, te))}
    results["test_events"] = int(((events.onset - C.START) / pd.Timedelta(days=1) >= C.VAL_END_DAY).sum())

    joblib.dump(rf_bundle, C.MODELS_DIR / "random_forest.joblib")
    joblib.dump(if_bundle, C.MODELS_DIR / "isolation_forest.joblib")
    (C.OUTPUT_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    modeling.feature_importance(rf_bundle).head(25).to_csv(C.OUTPUT_DIR / "feature_importance.csv", index=False)
    test_out = pd.DataFrame({"random_forest_score": rf_score[te], "isolation_forest_score": if_score[te], "anomaly_label": y[te]})
    test_out.to_csv(C.OUTPUT_DIR / "test_scores.csv")
    plots.make_all(grid, feats, lab, events, rf_score, if_score, rf_bundle, if_bundle, te, running, y)
    (C.OUTPUT_DIR / "results_summary.md").write_text(plots.summary_markdown(results))
    return results


if __name__ == "__main__":
    out = run()
    print(json.dumps({k: v for k, v in out["models"].items()}, indent=2))
