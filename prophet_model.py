"""
prophet_model.py - Prophet-based forecasting for anomaly detection.

Prophet fits a trend + seasonality model on historical data.
Points that fall far outside the predicted confidence interval
are flagged as anomalies.
"""

import pandas as pd
import numpy as np
import pickle
import os
from loguru import logger

try:
    from prophet import Prophet
    _PROPHET_AVAILABLE = True
except ImportError:
    _PROPHET_AVAILABLE = False
    logger.warning("Prophet not installed – forecasting model disabled.")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "prophet_model.pkl")


class ProphetAnomalyDetector:
    """Wraps Facebook Prophet for time-series anomaly detection."""

    def __init__(self):
        self.model: "Prophet | None" = None
        self.is_fitted = False

    # ── Training ───────────────────────────────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> None:
        """
        df must have columns: 'ds' (datetime) and 'y' (numeric value).
        """
        if not _PROPHET_AVAILABLE:
            logger.warning("Prophet training skipped.")
            return

        self.model = Prophet(
            interval_width=0.95,
            daily_seasonality=True,
            weekly_seasonality=True,
        )
        self.model.fit(df)
        self.is_fitted = True

        with open(MODEL_PATH, "wb") as f:
            pickle.dump(self.model, f)
        logger.info("Prophet model fitted and saved.")

    # ── Forecasting & Detection ────────────────────────────────────────────────

    def detect_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect anomalies in a dataframe with 'ds' and 'y' columns.
        Returns df with added columns: yhat, yhat_lower, yhat_upper, is_anomaly.
        """
        if not _PROPHET_AVAILABLE:
            df["is_anomaly"] = False
            return df

        if not self.is_fitted:
            self._load()

        forecast = self.model.predict(df[["ds"]])
        result = df.copy()
        result["yhat"]       = forecast["yhat"].values
        result["yhat_lower"] = forecast["yhat_lower"].values
        result["yhat_upper"] = forecast["yhat_upper"].values
        result["is_anomaly"] = (result["y"] < result["yhat_lower"]) | \
                               (result["y"] > result["yhat_upper"])
        result["deviation"]  = np.abs(result["y"] - result["yhat"])
        return result

    def forecast_future(self, periods: int = 24, freq: str = "H") -> pd.DataFrame:
        """Generate future forecast for dashboard display."""
        if not _PROPHET_AVAILABLE or not self.is_fitted:
            return pd.DataFrame()

        future = self.model.make_future_dataframe(periods=periods, freq=freq)
        forecast = self.model.predict(future)
        return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(periods)

    # ── Persistence ────────────────────────────────────────────────────────────

    def _load(self):
        if os.path.exists(MODEL_PATH) and _PROPHET_AVAILABLE:
            with open(MODEL_PATH, "rb") as f:
                self.model = pickle.load(f)
            self.is_fitted = True
            logger.info("Prophet model loaded from disk.")
        else:
            logger.warning("Prophet model not found. Please train it first.")


# Singleton
prophet_detector = ProphetAnomalyDetector()
