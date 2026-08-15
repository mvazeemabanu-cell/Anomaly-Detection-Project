"""
isolation_forest.py - Isolation Forest anomaly detection model.

Isolation Forest works by randomly partitioning data and measuring
how quickly a point can be isolated. Anomalies are isolated faster.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import pickle
import os
from loguru import logger


MODEL_PATH = os.path.join(os.path.dirname(__file__), "isolation_forest.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "scaler.pkl")


class AnomalyDetectorIF:
    """Wrapper around scikit-learn IsolationForest."""

    def __init__(self, contamination: float = 0.08, n_estimators: int = 100):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=42,
            n_jobs=-1,
        )
        self.scaler = StandardScaler()
        self.is_fitted = False

    # ── Training ───────────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray) -> None:
        """Train the model on normal (baseline) data."""
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        self.is_fitted = True
        self._save()
        logger.info(f"IsolationForest fitted on {len(X)} samples.")

    # ── Prediction ─────────────────────────────────────────────────────────────

    def predict(self, X: np.ndarray) -> dict:
        """
        Returns:
            {
                'is_anomaly': bool,
                'score': float,          # negative = more anomalous
                'severity': str          # LOW / MEDIUM / HIGH / CRITICAL
            }
        """
        if not self.is_fitted:
            self._load()

        X_scaled = self.scaler.transform(X.reshape(1, -1) if X.ndim == 1 else X)
        raw_scores = self.model.score_samples(X_scaled)        # lower = more anomalous
        labels = self.model.predict(X_scaled)                  # -1 = anomaly, 1 = normal

        score = float(raw_scores[0])
        is_anomaly = int(labels[0]) == -1

        severity = self._score_to_severity(score)

        return {
            "is_anomaly": is_anomaly,
            "score": score,
            "severity": severity,
        }

    def predict_batch(self, X: np.ndarray) -> list[dict]:
        """Predict on a batch of data points."""
        if not self.is_fitted:
            self._load()

        X_scaled = self.scaler.transform(X)
        raw_scores = self.model.score_samples(X_scaled)
        labels = self.model.predict(X_scaled)

        results = []
        for score, label in zip(raw_scores, labels):
            results.append({
                "is_anomaly": int(label) == -1,
                "score": float(score),
                "severity": self._score_to_severity(float(score)),
            })
        return results

    # ── Helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _score_to_severity(score: float) -> str:
        """Map isolation score to human-readable severity."""
        if score > -0.1:
            return "LOW"
        elif score > -0.2:
            return "MEDIUM"
        elif score > -0.35:
            return "HIGH"
        else:
            return "CRITICAL"

    def _save(self) -> None:
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(self.model, f)
        with open(SCALER_PATH, "wb") as f:
            pickle.dump(self.scaler, f)
        logger.info("Model saved to disk.")

    def _load(self) -> None:
        if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
            with open(MODEL_PATH, "rb") as f:
                self.model = pickle.load(f)
            with open(SCALER_PATH, "rb") as f:
                self.scaler = pickle.load(f)
            self.is_fitted = True
            logger.info("Model loaded from disk.")
        else:
            # Auto-train on synthetic baseline data
            logger.warning("No saved model found. Training on synthetic baseline...")
            from backend.utils.data_generator import generate_normal_data
            X = generate_normal_data(n_samples=2000)
            self.fit(X)


# Singleton instance shared across the app
detector = AnomalyDetectorIF()
