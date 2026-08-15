"""
train_models.py - Script to train all ML models upfront.
Run: python scripts/train_models.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from loguru import logger


def train_isolation_forest():
    print("\n[1/3] Training Isolation Forest...")
    from backend.models.isolation_forest import AnomalyDetectorIF
    from backend.utils.data_generator import generate_normal_data

    X = generate_normal_data(n_samples=5000)
    model = AnomalyDetectorIF(contamination=0.08, n_estimators=200)
    model.fit(X)

    # Quick eval
    from backend.utils.data_generator import generate_anomalous_point
    X_normal = generate_normal_data(n_samples=200)
    X_anomalous = np.vstack([generate_anomalous_point() for _ in range(50)])

    normal_results   = model.predict_batch(X_normal)
    anomaly_results  = model.predict_batch(X_anomalous)

    tp = sum(1 for r in anomaly_results if r["is_anomaly"])
    tn = sum(1 for r in normal_results if not r["is_anomaly"])

    print(f"   ✅ Isolation Forest trained on 5000 samples.")
    print(f"   Precision (true anomalies detected): {tp}/{len(X_anomalous)} = {tp/len(X_anomalous)*100:.1f}%")
    print(f"   Specificity (true normals kept):    {tn}/{len(X_normal)} = {tn/len(X_normal)*100:.1f}%")


def train_prophet():
    print("\n[2/3] Training Prophet (time-series forecasting)...")
    try:
        from backend.models.prophet_model import ProphetAnomalyDetector
        from backend.utils.data_generator import generate_time_series_df

        df = generate_time_series_df(n_points=720)  # 30 days hourly
        detector = ProphetAnomalyDetector()
        detector.fit(df)
        print("   ✅ Prophet trained on 720 hourly data points (30 days).")
    except ImportError:
        print("   ⚠️  Prophet not installed. Skipping.")


def train_lstm():
    print("\n[3/3] Training LSTM Autoencoder (time-series anomaly)...")
    try:
        from backend.models.lstm_model import LSTMAnomalyDetector, SEQUENCE_LENGTH, N_FEATURES
        from backend.utils.data_generator import generate_normal_data

        # Build sequences from normal data
        X = generate_normal_data(n_samples=3000)
        sequences = []
        for i in range(len(X) - SEQUENCE_LENGTH):
            sequences.append(X[i : i + SEQUENCE_LENGTH])
        sequences = np.array(sequences)

        detector = LSTMAnomalyDetector()
        detector.fit(sequences, epochs=15, batch_size=64)
        print(f"   ✅ LSTM trained on {len(sequences)} sequences of length {SEQUENCE_LENGTH}.")
        print(f"   Reconstruction threshold: {detector.threshold:.6f}")
    except Exception as e:
        print(f"   ⚠️  LSTM training failed: {e}")
        print("   (Install TensorFlow to enable LSTM: pip install tensorflow)")


if __name__ == "__main__":
    print("=" * 60)
    print("  AI Anomaly Detection — Model Training Script")
    print("=" * 60)

    train_isolation_forest()
    train_prophet()
    train_lstm()

    print("\n" + "=" * 60)
    print("✅ All models trained and saved to backend/models/")
    print("   Now start the API: uvicorn backend.main:app --reload")
    print("=" * 60)
