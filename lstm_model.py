"""
lstm_model.py - LSTM-based time-series anomaly detection.

Strategy: Train an LSTM autoencoder on normal sequences.
At inference, a high reconstruction error signals an anomaly.
"""

import numpy as np
import os
import pickle
from loguru import logger

# Lazy-import keras to avoid slow startup when LSTM is not needed
_KERAS_AVAILABLE = False
try:
    import tensorflow as tf
    from tensorflow import keras
    _KERAS_AVAILABLE = True
except ImportError:
    logger.warning("TensorFlow not available – LSTM model disabled.")

SEQUENCE_LENGTH = 20   # number of time steps per window
N_FEATURES = 5         # must match feature vector width
MODEL_PATH = os.path.join(os.path.dirname(__file__), "lstm_autoencoder.keras")
THRESHOLD_PATH = os.path.join(os.path.dirname(__file__), "lstm_threshold.pkl")


def _build_autoencoder(seq_len: int, n_features: int):
    """Build a simple LSTM autoencoder."""
    inputs = keras.Input(shape=(seq_len, n_features))

    # Encoder
    encoded = keras.layers.LSTM(64, activation="relu", return_sequences=False)(inputs)
    encoded = keras.layers.RepeatVector(seq_len)(encoded)

    # Decoder
    decoded = keras.layers.LSTM(64, activation="relu", return_sequences=True)(encoded)
    outputs = keras.layers.TimeDistributed(keras.layers.Dense(n_features))(decoded)

    autoencoder = keras.Model(inputs, outputs)
    autoencoder.compile(optimizer="adam", loss="mse")
    return autoencoder


class LSTMAnomalyDetector:
    """LSTM autoencoder for sequence-level anomaly detection."""

    def __init__(self):
        self.model = None
        self.threshold = None          # reconstruction error threshold
        self.is_fitted = False
        self._buffer: list[np.ndarray] = []   # rolling window buffer

    # ── Training ───────────────────────────────────────────────────────────────

    def fit(self, sequences: np.ndarray, epochs: int = 10, batch_size: int = 32):
        """
        sequences: shape (n_samples, SEQUENCE_LENGTH, N_FEATURES)
        """
        if not _KERAS_AVAILABLE:
            logger.warning("LSTM training skipped – TensorFlow not installed.")
            return

        self.model = _build_autoencoder(SEQUENCE_LENGTH, N_FEATURES)
        self.model.fit(
            sequences, sequences,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.1,
            verbose=0,
        )

        # Compute threshold as mean + 3*std of training reconstruction errors
        reconstructed = self.model.predict(sequences, verbose=0)
        mse = np.mean(np.power(sequences - reconstructed, 2), axis=(1, 2))
        self.threshold = float(np.mean(mse) + 3 * np.std(mse))
        self.is_fitted = True

        self.model.save(MODEL_PATH)
        with open(THRESHOLD_PATH, "wb") as f:
            pickle.dump(self.threshold, f)
        logger.info(f"LSTM trained. Threshold={self.threshold:.6f}")

    # ── Prediction ─────────────────────────────────────────────────────────────

    def predict_sequence(self, sequence: np.ndarray) -> dict:
        """
        sequence: shape (SEQUENCE_LENGTH, N_FEATURES)
        Returns detection result dict.
        """
        if not _KERAS_AVAILABLE:
            return {"is_anomaly": False, "score": 0.0, "severity": "LOW", "error": "LSTM unavailable"}

        if not self.is_fitted:
            self._load()

        seq = sequence.reshape(1, SEQUENCE_LENGTH, N_FEATURES)
        reconstructed = self.model.predict(seq, verbose=0)
        mse = float(np.mean(np.power(seq - reconstructed, 2)))

        is_anomaly = mse > self.threshold
        ratio = mse / (self.threshold + 1e-9)

        severity = "LOW"
        if ratio > 3:
            severity = "CRITICAL"
        elif ratio > 2:
            severity = "HIGH"
        elif ratio > 1.5:
            severity = "MEDIUM"

        return {
            "is_anomaly": is_anomaly,
            "score": mse,
            "threshold": self.threshold,
            "severity": severity,
        }

    def add_to_buffer(self, feature_vector: np.ndarray) -> dict | None:
        """
        Add one feature vector to rolling buffer.
        Returns prediction when buffer is full (SEQUENCE_LENGTH points).
        """
        self._buffer.append(feature_vector)
        if len(self._buffer) > SEQUENCE_LENGTH:
            self._buffer.pop(0)
        if len(self._buffer) == SEQUENCE_LENGTH:
            seq = np.stack(self._buffer)
            return self.predict_sequence(seq)
        return None

    # ── Persistence ────────────────────────────────────────────────────────────

    def _load(self):
        if os.path.exists(MODEL_PATH) and _KERAS_AVAILABLE:
            self.model = keras.models.load_model(MODEL_PATH)
            with open(THRESHOLD_PATH, "rb") as f:
                self.threshold = pickle.load(f)
            self.is_fitted = True
            logger.info("LSTM model loaded from disk.")
        else:
            logger.warning("LSTM model not found on disk. Train it first via /train endpoint.")


# Singleton
lstm_detector = LSTMAnomalyDetector()
