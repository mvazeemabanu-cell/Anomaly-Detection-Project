"""
simulation.py - Streaming simulation using WebSocket + background task.

The /ws/stream WebSocket endpoint pushes a new data point every N seconds,
runs it through the agent pipeline, and broadcasts the result to connected clients.
"""

import asyncio
import json
import os
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Depends
from sqlalchemy.orm import Session
from loguru import logger

from backend.utils.data_generator import stream_data_point
from backend.agents.agents import run_pipeline
from backend.database import get_db, DataPoint, Anomaly, Alert

router = APIRouter(tags=["simulation"])

# Track connected WebSocket clients
_clients: list[WebSocket] = []

SIMULATION_INTERVAL = float(os.getenv("SIMULATION_INTERVAL", "2"))
ANOMALY_RATE        = float(os.getenv("ANOMALY_RATE", "0.08"))


@router.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    """
    WebSocket endpoint that streams real-time anomaly detection results.
    Frontend connects here to receive live data.
    """
    await websocket.accept()
    _clients.append(websocket)
    logger.info(f"[WS] Client connected. Total: {len(_clients)}")

    try:
        while True:
            # Generate next simulated data point
            raw = stream_data_point(anomaly_rate=ANOMALY_RATE)

            # Run through multi-agent pipeline (sync in async context via executor)
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(None, run_pipeline, raw)

            # Build payload for frontend
            payload = {
                "timestamp":       raw["timestamp"],
                "source":          raw["source"],
                "value":           raw["value"],
                "features":        raw["features"],
                "is_anomaly":      result["is_anomaly"],
                "severity":        result.get("severity", "LOW"),
                "anomaly_score":   result.get("anomaly_score", 0.0),
                "anomaly_type":    result.get("anomaly_type", ""),
                "explanation":     result.get("explanation", ""),
                "root_cause":      result.get("root_cause", ""),
                "alert_title":     result.get("alert_title", ""),
                "alert_summary":   result.get("alert_summary", ""),
            }

            await websocket.send_text(json.dumps(payload))
            await asyncio.sleep(SIMULATION_INTERVAL)

    except WebSocketDisconnect:
        _clients.remove(websocket)
        logger.info(f"[WS] Client disconnected. Total: {len(_clients)}")
    except Exception as e:
        logger.error(f"[WS] Error: {e}")
        if websocket in _clients:
            _clients.remove(websocket)


@router.post("/api/simulate/batch")
def simulate_batch(n: int = 50, db: Session = Depends(get_db)):
    """
    Generate and process N data points synchronously.
    Useful for populating the database quickly for demo purposes.
    """
    results = []
    for _ in range(n):
        raw = stream_data_point(anomaly_rate=ANOMALY_RATE)
        result = run_pipeline(raw)

        dp = DataPoint(
            source        = raw["source"],
            value         = raw["value"],
            feature_json  = raw["features"],
            is_anomaly    = result["is_anomaly"],
            anomaly_score = result.get("anomaly_score", 0.0),
        )
        db.add(dp)
        db.flush()

        if result["is_anomaly"]:
            anomaly = Anomaly(
                data_point_id = dp.id,
                anomaly_type  = result.get("anomaly_type", "unknown"),
                severity      = result.get("severity", "LOW"),
                score         = result.get("anomaly_score", 0.0),
                explanation   = result.get("explanation", ""),
                root_cause    = result.get("root_cause", ""),
                feature_json  = raw["features"],
            )
            db.add(anomaly)
            db.flush()

            alert = Alert(
                anomaly_id = anomaly.id,
                title      = result.get("alert_title", ""),
                message    = result.get("alert_message", ""),
                severity   = result.get("severity", "LOW"),
                summary    = result.get("alert_summary", ""),
            )
            db.add(alert)

        results.append({
            "is_anomaly": result["is_anomaly"],
            "severity":   result.get("severity", "LOW"),
        })

    db.commit()

    n_anomalies = sum(1 for r in results if r["is_anomaly"])
    return {
        "processed":     n,
        "anomalies":     n_anomalies,
        "anomaly_rate":  round(n_anomalies / n * 100, 2),
        "message":       f"Simulated {n} data points, found {n_anomalies} anomalies.",
    }
