"""
isolation_forest.py
-------------------
Trains and runs an Isolation Forest model on log feature vectors.
Anomalies are log lines whose behavior deviates significantly from
the learned baseline (high CPU, memory, latency spikes, error statuses).
"""

import json
import pickle
from pathlib import Path
from typing import List, Tuple

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from ingest.log_parser import LogRecord

MODEL_PATH = Path("models/isolation_forest.pkl")
SCALER_PATH = Path("models/scaler.pkl")


class LogAnomalyDetector:
    """
    Wraps an Isolation Forest with a StandardScaler.
    contamination: expected fraction of anomalies in training data.
    """

    def __init__(self, contamination: float = 0.05, random_state: int = 42):
        self.contamination = contamination
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
        )
        self.is_fitted = False

    def fit(self, records: List[LogRecord]) -> "LogAnomalyDetector":
        """Train on a list of LogRecord objects."""
        X = np.array([r.to_features() for r in records])
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        self.is_fitted = True
        print(f"[IsolationForest] Trained on {len(records)} records.")
        return self

    def predict(self, records: List[LogRecord]) -> Tuple[List[bool], List[float]]:
        """
        Returns:
            is_anomaly: list of booleans (True = anomaly)
            scores: list of raw anomaly scores (more negative = more anomalous)
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        X = np.array([r.to_features() for r in records])
        X_scaled = self.scaler.transform(X)
        preds = self.model.predict(X_scaled)          # 1 = normal, -1 = anomaly
        scores = self.model.score_samples(X_scaled)   # lower = more anomalous
        is_anomaly = [p == -1 for p in preds]
        return is_anomaly, scores.tolist()

    def save(self):
        MODEL_PATH.parent.mkdir(exist_ok=True)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(self.model, f)
        with open(SCALER_PATH, "wb") as f:
            pickle.dump(self.scaler, f)
        print(f"[IsolationForest] Model saved to {MODEL_PATH}")

    @classmethod
    def load(cls) -> "LogAnomalyDetector":
        detector = cls()
        with open(MODEL_PATH, "rb") as f:
            detector.model = pickle.load(f)
        with open(SCALER_PATH, "rb") as f:
            detector.scaler = pickle.load(f)
        detector.is_fitted = True
        print("[IsolationForest] Model loaded from disk.")
        return detector


def train_from_file(log_path: str, save: bool = True) -> LogAnomalyDetector:
    """Convenience function: parse a log file and train the detector."""
    from ingest.log_parser import parse_file
    records = parse_file(log_path)
    detector = LogAnomalyDetector()
    detector.fit(records)
    if save:
        detector.save()
    return detector


if __name__ == "__main__":
    detector = train_from_file("data/sample_logs.txt")
    from ingest.log_parser import parse_file
    records = parse_file("data/sample_logs.txt")
    is_anomaly, scores = detector.predict(records)
    anomalies = [r for r, a in zip(records, is_anomaly) if a]
    print(f"\nDetected {len(anomalies)} anomalies out of {len(records)} records:")
    for rec in anomalies:
        print(f"  [{rec.timestamp}] {rec.level} {rec.service} "
              f"cpu={rec.cpu} mem={rec.mem} latency={rec.latency_ms}ms status={rec.status}")
