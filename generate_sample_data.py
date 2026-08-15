"""
generate_sample_data.py - Standalone script to generate sample CSV dataset.
Run: python scripts/generate_sample_data.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

random.seed(42)
np.random.seed(42)

FEATURE_NAMES = ["cpu_pct", "mem_pct", "net_mbps", "txn_amount", "latency_ms"]
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "sample_data.csv")


def generate_dataset(n_rows: int = 500) -> pd.DataFrame:
    """Generate a mixed normal/anomalous dataset."""
    records = []
    start_time = datetime.utcnow() - timedelta(minutes=n_rows)

    for i in range(n_rows):
        ts = start_time + timedelta(minutes=i)
        is_anomaly = random.random() < 0.08  # 8% anomaly rate

        if is_anomaly:
            atype = random.choice(["spike", "drift", "drop"])
            if atype == "spike":
                # One feature goes very high
                base = [
                    np.random.normal(45, 10),
                    np.random.normal(60, 8),
                    np.random.normal(200, 40),
                    np.random.normal(500, 100),
                    np.random.normal(80, 15),
                ]
                idx = random.randint(0, 4)
                base[idx] *= random.uniform(3, 6)
            elif atype == "drift":
                # All features slightly off
                base = [
                    np.random.normal(80, 5),
                    np.random.normal(88, 5),
                    np.random.normal(450, 20),
                    np.random.normal(1200, 100),
                    np.random.normal(200, 20),
                ]
            else:
                # Near-zero drop (sensor failure / outage)
                base = [
                    random.uniform(0, 2),
                    random.uniform(0, 5),
                    random.uniform(0, 10),
                    random.uniform(0, 20),
                    random.uniform(500, 2000),
                ]
            label = 1
        else:
            base = [
                np.random.normal(45, 10),
                np.random.normal(60, 8),
                np.random.normal(200, 40),
                np.random.normal(500, 100),
                np.random.normal(80, 15),
            ]
            label = 0

        # Clip to realistic ranges
        base[0] = max(0, min(200, base[0]))   # cpu can spike above 100 in anomaly
        base[1] = max(0, min(100, base[1]))
        base[2] = max(0, base[2])
        base[3] = max(0, base[3])
        base[4] = max(0, base[4])

        records.append({
            "timestamp":   ts.isoformat(),
            "cpu_pct":     round(base[0], 2),
            "mem_pct":     round(base[1], 2),
            "net_mbps":    round(base[2], 2),
            "txn_amount":  round(base[3], 2),
            "latency_ms":  round(base[4], 2),
            "label":       label,   # 0=normal, 1=anomaly (for evaluation)
        })

    return pd.DataFrame(records)


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500

    print(f"Generating {n} data points...")
    df = generate_dataset(n_rows=n)
    df.to_csv(OUTPUT_PATH, index=False)

    n_anomalies = df["label"].sum()
    print(f"✅ Saved to: {OUTPUT_PATH}")
    print(f"   Total rows  : {len(df)}")
    print(f"   Anomalies   : {n_anomalies} ({n_anomalies/len(df)*100:.1f}%)")
    print(f"   Normal      : {len(df) - n_anomalies}")
    print(f"\nColumns: {list(df.columns)}")
    print(df.head(5).to_string(index=False))
