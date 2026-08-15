"""
data_generator.py - Generates synthetic streaming data for demo/testing.

Produces 5-feature vectors representing a mix of:
  - CPU usage
  - Memory usage
  - Network throughput
  - Transaction amount
  - Latency (ms)
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from faker import Faker
import random

fake = Faker()
rng = np.random.default_rng(42)

N_FEATURES = 5
FEATURE_NAMES = ["cpu_pct", "mem_pct", "net_mbps", "txn_amount", "latency_ms"]


def generate_normal_data(n_samples: int = 1000) -> np.ndarray:
    """
    Generate a numpy array of normal (non-anomalous) feature vectors.
    Shape: (n_samples, N_FEATURES)
    """
    cpu      = rng.normal(loc=45, scale=10, size=n_samples).clip(0, 100)
    mem      = rng.normal(loc=60, scale=8,  size=n_samples).clip(0, 100)
    net      = rng.normal(loc=200, scale=40, size=n_samples).clip(0)
    txn      = rng.normal(loc=500, scale=100, size=n_samples).clip(0)
    latency  = rng.normal(loc=80, scale=15, size=n_samples).clip(0)
    return np.column_stack([cpu, mem, net, txn, latency])


def generate_anomalous_point(anomaly_type: str = "random") -> np.ndarray:
    """
    Generate a single anomalous feature vector.
    anomaly_type: 'spike' | 'drop' | 'random'
    """
    base = generate_normal_data(1)[0]

    if anomaly_type == "spike" or (anomaly_type == "random" and random.random() < 0.5):
        # Random feature spike (3-6 sigma above normal)
        idx = random.randint(0, N_FEATURES - 1)
        base[idx] *= random.uniform(3, 6)
    else:
        # Multi-feature drift
        base += rng.normal(loc=0, scale=50, size=N_FEATURES)

    return base.clip(0)


def stream_data_point(anomaly_rate: float = 0.08) -> dict:
    """
    Generate a single streaming data point.
    Returns a dict with features + metadata.
    """
    is_anomaly = random.random() < anomaly_rate

    if is_anomaly:
        anomaly_type = random.choice(["spike", "drop", "random"])
        features = generate_anomalous_point(anomaly_type)
    else:
        features = generate_normal_data(1)[0]

    return {
        "timestamp": datetime.utcnow().isoformat(),
        "source": random.choice(["server-01", "server-02", "gateway", "db-node"]),
        "value": float(features[0]),           # primary value (cpu)
        "features": {
            name: float(val)
            for name, val in zip(FEATURE_NAMES, features)
        },
        "_ground_truth_anomaly": is_anomaly,   # only for evaluation, not sent to agents
    }


def generate_time_series_df(n_points: int = 500) -> pd.DataFrame:
    """
    Generate a time-series DataFrame for Prophet training.
    Columns: ds (datetime), y (float)
    """
    start = datetime.utcnow() - timedelta(hours=n_points)
    timestamps = [start + timedelta(hours=i) for i in range(n_points)]
    values = []
    for i in range(n_points):
        # Sinusoidal base + noise + occasional spikes
        base = 50 + 20 * np.sin(2 * np.pi * i / 24)   # daily seasonality
        noise = rng.normal(0, 5)
        spike = rng.normal(80, 10) if random.random() < 0.05 else 0
        values.append(base + noise + spike)

    return pd.DataFrame({"ds": timestamps, "y": values})


def generate_csv_dataset(n_rows: int = 500, filepath: str = "data/sample_data.csv") -> str:
    """Write a sample CSV file for upload testing."""
    import os
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    normal = generate_normal_data(int(n_rows * 0.9))
    anomalous = np.vstack([generate_anomalous_point() for _ in range(int(n_rows * 0.1))])
    X = np.vstack([normal, anomalous])
    labels = np.array([0] * len(normal) + [1] * len(anomalous))
    idx = np.random.permutation(len(X))
    X, labels = X[idx], labels[idx]

    df = pd.DataFrame(X, columns=FEATURE_NAMES)
    df["label"] = labels
    df["timestamp"] = [
        (datetime.utcnow() - timedelta(minutes=len(df) - i)).isoformat()
        for i in range(len(df))
    ]
    df.to_csv(filepath, index=False)
    return filepath
