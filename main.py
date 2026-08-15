"""
main.py - FastAPI application entry point.

Starts the multi-agent anomaly detection backend.
Run with: uvicorn backend.main:app --reload
"""

import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from dotenv import load_dotenv

load_dotenv()

from backend.database import create_tables
from backend.routes.detection import router as detection_router
from backend.routes.alerts import router as alerts_router
from backend.routes.simulation import router as simulation_router


# ─── Lifespan (startup / shutdown) ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    On startup:
      1. Create database tables
      2. Train models if not already trained
    """
    logger.info("🚀 Starting AI Agent Anomaly Detection System...")

    # Create DB tables
    create_tables()
    logger.info("✅ Database tables ready.")

    # Auto-train Isolation Forest on first run
    from backend.models.isolation_forest import detector as if_detector
    if not if_detector.is_fitted:
        logger.info("🔧 Auto-training Isolation Forest on synthetic baseline data...")
        from backend.utils.data_generator import generate_normal_data
        X = generate_normal_data(n_samples=3000)
        if_detector.fit(X)
        logger.info("✅ Isolation Forest trained.")

    logger.info("🤖 Multi-agent pipeline ready (LangGraph).")
    logger.info("🌐 API docs: http://localhost:8000/docs")
    logger.info("📡 WebSocket stream: ws://localhost:8000/ws/stream")

    yield

    logger.info("👋 Shutting down...")


# ─── App ────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title       = "AI Agent-Based Anomaly Detection",
    description = "Multi-agent system for real-time anomaly detection using LangGraph + ML models.",
    version     = "1.0.0",
    lifespan    = lifespan,
)

# Allow cross-origin requests (for Streamlit / React frontends)
app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

# Register routers
app.include_router(detection_router)
app.include_router(alerts_router)
app.include_router(simulation_router)


@app.get("/", tags=["health"])
def root():
    return {
        "status":  "running",
        "message": "AI Agent Anomaly Detection System",
        "docs":    "/docs",
        "redoc":   "/redoc",
    }


@app.get("/health", tags=["health"])
def health():
    return {"status": "ok"}
