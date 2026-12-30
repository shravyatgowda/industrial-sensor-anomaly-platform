"""Model training, threshold selection and evaluation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from . import config as C
from .features import feature_names

TARGET_FAR = 0.02  # validation false-alarm rate used to pick the threshold


@dataclass
class ModelBundle:
    kind: str  # "random_forest" | "isolation_forest"
    model: object
    scaler: StandardScaler | None
    feature_names: list[str]
    threshold: float

    def score(self, feats: pd.DataFrame) -> np.ndarray:
        X = feats[self.feature_names].to_numpy()
        if self.kind == "random_forest":
            return self.model.predict_proba(X)[:, 1]
        Xs = self.scaler.transform(X)
        return -self.model.score_samples(Xs)  # higher = more anomalous


def train_random_forest(X: pd.DataFrame, y: np.ndarray, seed: int = C.SEED) -> RandomForestClassifier:
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
    return rf.fit(X.to_numpy(), y)


def train_isolation_forest(X_normal: pd.DataFrame, seed: int = C.SEED) -> tuple[IsolationForest, StandardScaler]:
    scaler = StandardScaler().fit(X_normal.to_numpy())
    iso = IsolationForest(n_estimators=300, contamination="auto", random_state=seed, n_jobs=-1)
    iso.fit(scaler.transform(X_normal.to_numpy()))
    return iso, scaler


def threshold_for_far(scores: np.ndarray, y: np.ndarray, far: float = TARGET_FAR) -> float:
    """Smallest threshold whose false-alarm rate on negatives is <= far."""
    neg = np.sort(scores[y == 0])
    return float(np.quantile(neg, 1.0 - far))


def point_metrics(y: np.ndarray, score: np.ndarray, thr: float) -> dict:
    pred = (score >= thr).astype(int)
    neg = (y == 0).sum()
    return {
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "false_alarm_rate": float(((pred == 1) & (y == 0)).sum() / max(neg, 1)),
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
        "n_positive": int(y.sum()),
        "n_negative": int(neg),
    }


def alert_episodes(flag: np.ndarray, index: pd.DatetimeIndex, k: int = C.DEBOUNCE_MINUTES) -> list[pd.Timestamp]:
    """Timestamps at which k consecutive flagged minutes complete (one per episode)."""
    out, run, active = [], 0, False
    for i, f in enumerate(flag):
        run = run + 1 if f else 0
        if run >= k and not active:
            out.append(index[i])
            active = True
        if not f:
            active = False
    return out


def event_metrics(score: pd.Series, thr: float, events: pd.DataFrame, labels: pd.DataFrame, k: int = C.DEBOUNCE_MINUTES) -> dict:
    """Event-level view: was each fault caught before its breach, and how early?"""
    mask = labels["downtime"] == 0
    s = score[mask]
    alerts = alert_episodes((s >= thr).to_numpy(), s.index, k)
    leads, detected = [], 0
    ev_in = events[(events.breach >= s.index.min()) & (events.onset <= s.index.max())]
    for ev in ev_in.itertuples():
        hit = [a for a in alerts if ev.onset <= a < ev.breach]
        if hit:
            detected += 1
            leads.append((ev.breach - hit[0]).total_seconds() / 60.0)
    inside = np.zeros(len(alerts), dtype=bool)
    for j, a in enumerate(alerts):
        inside[j] = any((ev.onset <= a < ev.breach) for ev in ev_in.itertuples())
    days = max((s.index.max() - s.index.min()).total_seconds() / 86400.0, 1e-9)
    return {
        "events": int(len(ev_in)),
        "events_detected": int(detected),
        "event_recall": float(detected / max(len(ev_in), 1)),
        "median_lead_minutes": float(np.median(leads)) if leads else None,
        "min_lead_minutes": float(np.min(leads)) if leads else None,
        "lead_minutes_per_event": [round(x, 1) for x in leads],
        "false_alert_episodes": int((~inside).sum()),
        "false_alert_episodes_per_day": float((~inside).sum() / days),
    }


def feature_importance(bundle: ModelBundle) -> pd.DataFrame:
    if bundle.kind != "random_forest":
        return pd.DataFrame()
    imp = pd.Series(bundle.model.feature_importances_, index=bundle.feature_names).sort_values(ascending=False)
    return imp.rename("importance").reset_index().rename(columns={"index": "feature"})
