"""
alerts.py - FastAPI routes for alerts and anomaly history.
"""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from sqlalchemy import desc
from pydantic import BaseModel
from typing import Optional
from datetime import datetime

from backend.database import get_db, Alert, Anomaly, DataPoint

router = APIRouter(prefix="/api", tags=["alerts"])


# ─── Pydantic Schemas ──────────────────────────────────────────────────────────

class AlertOut(BaseModel):
    id:        int
    timestamp: datetime
    title:     str
    message:   str
    severity:  str
    resolved:  bool
    summary:   Optional[str]

    class Config:
        from_attributes = True


class AnomalyOut(BaseModel):
    id:           int
    timestamp:    datetime
    anomaly_type: str
    severity:     str
    score:        float
    explanation:  Optional[str]
    root_cause:   Optional[str]

    class Config:
        from_attributes = True


class StatsOut(BaseModel):
    total_data_points:   int
    total_anomalies:     int
    total_alerts:        int
    unresolved_alerts:   int
    anomaly_rate_pct:    float
    severity_breakdown:  dict


# ─── Get Alerts ────────────────────────────────────────────────────────────────

@router.get("/alerts", response_model=list[AlertOut])
def get_alerts(
    limit:    int     = Query(50, ge=1, le=500),
    resolved: Optional[bool] = Query(None),
    db: Session = Depends(get_db),
):
    """Retrieve recent alerts, optionally filtered by resolved status."""
    q = db.query(Alert).order_by(desc(Alert.timestamp))
    if resolved is not None:
        q = q.filter(Alert.resolved == resolved)
    return q.limit(limit).all()


@router.patch("/alerts/{alert_id}/resolve")
def resolve_alert(alert_id: int, db: Session = Depends(get_db)):
    """Mark an alert as resolved."""
    alert = db.query(Alert).filter(Alert.id == alert_id).first()
    if not alert:
        from fastapi import HTTPException
        raise HTTPException(404, "Alert not found")
    alert.resolved = True
    db.commit()
    return {"status": "ok", "alert_id": alert_id}


# ─── Get Anomalies ─────────────────────────────────────────────────────────────

@router.get("/anomalies", response_model=list[AnomalyOut])
def get_anomalies(
    limit:    int = Query(100, ge=1, le=1000),
    severity: Optional[str] = Query(None),
    db: Session = Depends(get_db),
):
    """Retrieve detected anomaly records."""
    q = db.query(Anomaly).order_by(desc(Anomaly.timestamp))
    if severity:
        q = q.filter(Anomaly.severity == severity.upper())
    return q.limit(limit).all()


# ─── Dashboard Statistics ──────────────────────────────────────────────────────

@router.get("/stats", response_model=StatsOut)
def get_stats(db: Session = Depends(get_db)):
    """Aggregate statistics for the dashboard."""
    total_dp       = db.query(DataPoint).count()
    total_anomaly  = db.query(Anomaly).count()
    total_alerts   = db.query(Alert).count()
    unresolved     = db.query(Alert).filter(Alert.resolved == False).count()

    anomaly_rate = round(total_anomaly / max(total_dp, 1) * 100, 2)

    severity_breakdown = {}
    for sev in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]:
        severity_breakdown[sev] = db.query(Anomaly).filter(Anomaly.severity == sev).count()

    return StatsOut(
        total_data_points   = total_dp,
        total_anomalies     = total_anomaly,
        total_alerts        = total_alerts,
        unresolved_alerts   = unresolved,
        anomaly_rate_pct    = anomaly_rate,
        severity_breakdown  = severity_breakdown,
    )


# ─── Recent Data Points (for chart) ───────────────────────────────────────────

@router.get("/data-points")
def get_recent_data_points(
    limit: int = Query(200, ge=1, le=1000),
    db: Session = Depends(get_db),
):
    """Return recent data points for time-series chart."""
    points = (
        db.query(DataPoint)
        .order_by(desc(DataPoint.timestamp))
        .limit(limit)
        .all()
    )
    return [
        {
            "id":            p.id,
            "timestamp":     p.timestamp.isoformat(),
            "source":        p.source,
            "value":         p.value,
            "is_anomaly":    p.is_anomaly,
            "anomaly_score": p.anomaly_score,
            "features":      p.feature_json,
        }
        for p in reversed(points)   # return in chronological order
    ]
