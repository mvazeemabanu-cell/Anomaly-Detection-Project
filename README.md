# 🤖 AI Agent-Based Anomaly Detection Framework

A production-ready multi-agent system that monitors logs, transactions, and sensor data to detect unusual patterns in real time — with automatic explanations and alerts.

---

## 📁 Project Structure

```
anomaly_detection/
├── backend/
│   ├── __init__.py
│   ├── main.py                   # FastAPI entry point
│   ├── database.py               # SQLAlchemy models + DB setup
│   ├── agents/
│   │   ├── __init__.py
│   │   └── agents.py             # LangGraph multi-agent pipeline
│   ├── models/
│   │   ├── __init__.py
│   │   ├── isolation_forest.py   # Primary anomaly detector
│   │   ├── lstm_model.py         # Time-series LSTM autoencoder
│   │   └── prophet_model.py      # Forecasting-based detection
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── detection.py          # /detect, /upload, /train endpoints
│   │   ├── alerts.py             # /alerts, /anomalies, /stats endpoints
│   │   └── simulation.py         # WebSocket stream + batch simulation
│   └── utils/
│       ├── __init__.py
│       └── data_generator.py     # Synthetic data generation
├── frontend/
│   └── app.py                    # Streamlit dashboard
├── scripts/
│   ├── generate_sample_data.py   # Generate CSV dataset
│   ├── train_models.py           # Train all ML models
│   └── ws_client.py              # WebSocket client demo
├── data/
│   └── sample_data.csv           # (auto-generated)
├── .env                          # Environment variables
├── requirements.txt
└── README.md
```

---

## 🤖 Multi-Agent Architecture (LangGraph)

```
Raw Data → [Monitoring Agent] → [Detection Agent] → route?
                                                      ├─ Normal → END
                                                      └─ Anomaly → [Explanation Agent] → [Alert Agent] → END
```

| Agent | Role |
|---|---|
| **Monitoring Agent** | Validates and normalises incoming feature vectors |
| **Detection Agent** | Runs Isolation Forest + LSTM; sets severity |
| **Explanation Agent** | Identifies root features; classifies anomaly type |
| **Alert Agent** | Generates structured alert title, message, summary |

---

## 🚀 Step-by-Step Setup (VS Code)

### Step 1 — Clone / Open Project

Open the `anomaly_detection/` folder in VS Code.

### Step 2 — Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

> ⚠️ TensorFlow is large (~500 MB). If you want to skip LSTM, remove `tensorflow` and `keras` from `requirements.txt` — the system will still work with Isolation Forest + Prophet.

### Step 4 — Generate Sample Data

```bash
python scripts/generate_sample_data.py 500
```

This writes `data/sample_data.csv` with 500 rows (≈8% anomalies).

### Step 5 — Train ML Models (Optional — auto-trains on first API call)

```bash
python scripts/train_models.py
```

### Step 6 — Start the Backend API

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Visit **http://localhost:8000/docs** to see the interactive Swagger UI.

### Step 7 — Start the Streamlit Dashboard

Open a **new terminal** (keep the API running):

```bash
streamlit run frontend/app.py
```

Visit **http://localhost:8501** for the full dashboard.

### Step 8 — Populate the Dashboard

In the Streamlit sidebar, go to **⚙️ Settings** and click **▶️ Run Simulation** (100 points). This fills the database so the dashboard has data to show.

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/detect` | Run one data point through agent pipeline |
| `POST` | `/api/upload` | Upload CSV for batch detection |
| `POST` | `/api/train` | Retrain all models |
| `POST` | `/api/simulate/batch?n=100` | Generate N synthetic data points |
| `GET`  | `/api/stats` | Dashboard statistics |
| `GET`  | `/api/alerts` | List alerts |
| `GET`  | `/api/anomalies` | List anomaly records |
| `GET`  | `/api/data-points` | Recent data points for chart |
| `PATCH`| `/api/alerts/{id}/resolve` | Resolve an alert |
| `WS`   | `/ws/stream` | Real-time WebSocket stream |

---

## 🧪 Quick API Test (curl)

```bash
# Single point detection
curl -X POST http://localhost:8000/api/detect \
  -H "Content-Type: application/json" \
  -d '{
    "source": "server-01",
    "value": 95.0,
    "features": {
      "cpu_pct": 95.0,
      "mem_pct": 88.0,
      "net_mbps": 600.0,
      "txn_amount": 1800.0,
      "latency_ms": 350.0
    }
  }'

# Get stats
curl http://localhost:8000/api/stats

# Simulate 50 points
curl -X POST "http://localhost:8000/api/simulate/batch?n=50"
```

---

## 📡 WebSocket Real-Time Stream

```bash
python scripts/ws_client.py
```

Output example:
```
─────────────────────────────────────────────────────────────────────
Timestamp              Source       CPU%   MEM%  Status
─────────────────────────────────────────────────────────────────────
2026-04-09T10:00:01    server-01   44.2   58.3  ✅ Normal
2026-04-09T10:00:03    gateway     97.6   89.1  ⚠ ANOMALY [HIGH]
   └─ 🔴 [HIGH] Sudden CPU spike on gateway
      Root cause: Likely runaway process, DDoS burst...
```

---

## 🔧 Configuration (`.env`)

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_URL` | `sqlite:///./anomaly_detection.db` | Database connection |
| `SIMULATION_INTERVAL` | `2` | Seconds between WebSocket data points |
| `ANOMALY_RATE` | `0.08` | Fraction of anomalous points in simulation |

---

## 📊 ML Models Summary

| Model | Purpose | Library |
|-------|---------|---------|
| **Isolation Forest** | Primary point-anomaly detection | scikit-learn |
| **LSTM Autoencoder** | Sequence/pattern anomalies | TensorFlow/Keras |
| **Prophet** | Forecasting + deviation detection | prophet |

---

## 📦 Tech Stack

- **Backend**: Python 3.11+, FastAPI, SQLAlchemy
- **AI Agents**: LangGraph (directed stateful agent graph)
- **ML Models**: scikit-learn, TensorFlow, Prophet
- **Database**: SQLite (default) / PostgreSQL (optional)
- **Frontend**: Streamlit + Plotly
- **Streaming**: WebSocket (FastAPI native)
- **Data**: Faker + NumPy synthetic generator
