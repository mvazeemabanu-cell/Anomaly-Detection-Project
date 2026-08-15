"""
detection.py - FastAPI routes for data upload and anomaly detection.
"""

from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import Optional
import pandas as pd
import io
import numpy as np
from datetime import datetime
from loguru import logger

from backend.database import get_db, DataPoint, Anomaly, Alert
from backend.agents.agents import run_pipeline
from backend.models.isolation_forest import detector as if_detector

router = APIRouter(prefix="/api", tags=["detection"])


# ─── Pydantic Schemas ──────────────────────────────────────────────────────────

class DataPointIn(BaseModel):
    source:   str = "api"
    value:    float
    features: dict[str, float]


class DetectionResponse(BaseModel):
    is_anomaly:       bool
    severity:         str
    anomaly_score:    float
    detection_method: str
    anomaly_type:     Optional[str]
    explanation:      Optional[str]
    root_cause:       Optional[str]
    alert_title:      Optional[str]
    alert_summary:    Optional[str]
    data_point_id:    Optional[int]
    anomaly_id:       Optional[int]
    alert_id:         Optional[int]


# ─── Single Data Point Detection ───────────────────────────────────────────────

@router.post("/detect", response_model=DetectionResponse)
def detect_single(point: DataPointIn, db: Session = Depends(get_db)):
    """Run a single data point through the full multi-agent pipeline."""
    raw_data = {
        "timestamp": datetime.utcnow().isoformat(),
        "source":    point.source,
        "value":     point.value,
        "features":  point.features,
    }

    # Run multi-agent pipeline
    result = run_pipeline(raw_data)

    # Persist data point
    dp = DataPoint(
        source        = point.source,
        value         = point.value,
        feature_json  = point.features,
        is_anomaly    = result["is_anomaly"],
        anomaly_score = result["anomaly_score"],
    )
    db.add(dp)
    db.flush()

    anomaly_id = None
    alert_id   = None

    # Persist anomaly record if detected
    if result["is_anomaly"]:
        anomaly = Anomaly(
            data_point_id = dp.id,
            anomaly_type  = result.get("anomaly_type", "unknown"),
            severity      = result.get("severity", "LOW"),
            score         = result.get("anomaly_score", 0.0),
            explanation   = result.get("explanation", ""),
            root_cause    = result.get("root_cause", ""),
            feature_json  = point.features,
        )
        db.add(anomaly)
        db.flush()
        anomaly_id = anomaly.id

        # Persist alert
        alert = Alert(
            anomaly_id = anomaly.id,
            title      = result.get("alert_title", ""),
            message    = result.get("alert_message", ""),
            severity   = result.get("severity", "LOW"),
            summary    = result.get("alert_summary", ""),
        )
        db.add(alert)
        db.flush()
        alert_id = alert.id

    db.commit()

    return DetectionResponse(
        is_anomaly       = result["is_anomaly"],
        severity         = result.get("severity", "LOW"),
        anomaly_score    = result.get("anomaly_score", 0.0),
        detection_method = result.get("detection_method", ""),
        anomaly_type     = result.get("anomaly_type"),
        explanation      = result.get("explanation"),
        root_cause       = result.get("root_cause"),
        alert_title      = result.get("alert_title"),
        alert_summary    = result.get("alert_summary"),
        data_point_id    = dp.id,
        anomaly_id       = anomaly_id,
        alert_id         = alert_id,
    )


# ─── Bulk CSV Upload ────────────────────────────────────────────────────────────

@router.post("/upload")
async def upload_csv(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """
    Upload a CSV with columns: cpu_pct, mem_pct, net_mbps, txn_amount, latency_ms.
    Runs anomaly detection on each row.
    Returns summary statistics.
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(400, "Only CSV files are supported.")

    contents = await file.read()
    df = pd.read_csv(io.StringIO(contents.decode("utf-8")))

    required = ["cpu_pct", "mem_pct", "net_mbps", "txn_amount", "latency_ms"]
    missing  = [c for c in required if c not in df.columns]
    if missing:
        raise HTTPException(400, f"Missing columns: {missing}")

    X = df[required].fillna(0).values
    results = if_detector.predict_batch(X)

    n_anomalies = sum(1 for r in results if r["is_anomaly"])
    severity_counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}

    for idx, (row, res) in enumerate(zip(df.itertuples(), results)):
        features_dict = {col: float(getattr(row, col)) for col in required}
        dp = DataPoint(
            source        = "csv_upload",
            value         = float(features_dict["cpu_pct"]),
            feature_json  = features_dict,
            is_anomaly    = res["is_anomaly"],
            anomaly_score = res["score"],
        )
        db.add(dp)

        if res["is_anomaly"]:
            severity_counts[res["severity"]] += 1

    db.commit()

    return {
        "filename":        file.filename,
        "total_rows":      len(df),
        "anomalies_found": n_anomalies,
        "anomaly_rate":    round(n_anomalies / len(df) * 100, 2),
        "severity_counts": severity_counts,
        "message":         f"Processed {len(df)} rows; {n_anomalies} anomalies detected.",
    }


# ─── Train Models ──────────────────────────────────────────────────────────────

@router.post("/train")
def train_models(db: Session = Depends(get_db)):
    """
    (Re)train all ML models on synthetic baseline data.
    Call this once before using the detection endpoints.
    """
    from backend.utils.data_generator import generate_normal_data, generate_time_series_df
    from backend.models.prophet_model import prophet_detector

    # Train Isolation Forest
    X_normal = generate_normal_data(n_samples=3000)
    if_detector.fit(X_normal)

    # Train Prophet
    ts_df = generate_time_series_df(n_points=500)
    prophet_detector.fit(ts_df)

    return {"status": "ok", "message": "Models trained successfully."}
