"""
app.py - Streamlit Dashboard for AI Agent Anomaly Detection System.

Run with: streamlit run frontend/app.py
"""

import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import time
import json

# ─── Config ────────────────────────────────────────────────────────────────────

API_BASE = "http://localhost:8000/api"

st.set_page_config(
    page_title = "AI Anomaly Detection",
    page_icon  = "🔍",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    h1, h2, h3 {
        font-family: 'Space Mono', monospace;
    }
    .metric-card {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 100%);
        border: 1px solid #2d2d5e;
        border-radius: 12px;
        padding: 20px;
        margin: 8px 0;
        color: white;
    }
    .anomaly-badge-critical { background:#ff1744; color:white; padding:4px 12px; border-radius:20px; font-weight:700; font-size:12px; }
    .anomaly-badge-high     { background:#ff6d00; color:white; padding:4px 12px; border-radius:20px; font-weight:700; font-size:12px; }
    .anomaly-badge-medium   { background:#ffc107; color:black; padding:4px 12px; border-radius:20px; font-weight:700; font-size:12px; }
    .anomaly-badge-low      { background:#69f0ae; color:black; padding:4px 12px; border-radius:20px; font-weight:700; font-size:12px; }
    .alert-box {
        background: #1a0020;
        border-left: 4px solid #ff1744;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 6px 0;
        font-size: 14px;
    }
    .stButton > button {
        background: linear-gradient(90deg, #6200ea, #304ffe);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 8px 24px;
        font-family: 'Space Mono', monospace;
        font-weight: 700;
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #7c4dff, #536dfe);
        transform: translateY(-1px);
    }
</style>
""", unsafe_allow_html=True)


# ─── API Helpers ───────────────────────────────────────────────────────────────

def api_get(path: str, params: dict = None):
    try:
        r = requests.get(f"{API_BASE}{path}", params=params, timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API Error ({path}): {e}")
        return None


def api_post(path: str, payload: dict = None):
    try:
        r = requests.post(f"{API_BASE}{path}", json=payload, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API Error ({path}): {e}")
        return None


# ─── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🤖 AI Anomaly Detection")
    st.markdown("**Multi-Agent System** powered by LangGraph")
    st.divider()

    page = st.radio(
        "Navigation",
        ["📊 Live Dashboard", "🔍 Detect Anomaly", "📁 Upload CSV",
         "🚨 Alerts", "📈 Analytics", "⚙️ Settings"],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("**Agents Pipeline:**")
    st.markdown("1. 👁️ Monitoring Agent")
    st.markdown("2. 🔬 Detection Agent")
    st.markdown("3. 🧠 Explanation Agent")
    st.markdown("4. 🚨 Alert Agent")

    st.divider()
    st.caption(f"🟢 Connected to {API_BASE}")


# ═══ PAGE: LIVE DASHBOARD ═══════════════════════════════════════════════════════

if page == "📊 Live Dashboard":
    st.title("📊 Live Anomaly Detection Dashboard")

    # Stats row
    stats = api_get("/stats")
    if stats:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Total Data Points", f"{stats['total_data_points']:,}", delta=None)
        with c2:
            st.metric("Anomalies Detected", f"{stats['total_anomalies']:,}",
                      delta=f"{stats['anomaly_rate_pct']}%")
        with c3:
            st.metric("Total Alerts", f"{stats['total_alerts']:,}")
        with c4:
            st.metric("🔴 Unresolved", f"{stats['unresolved_alerts']:,}")

    st.divider()

    # Time-series chart
    col_chart, col_alerts = st.columns([2, 1])

    with col_chart:
        st.subheader("📡 Real-Time Data Stream")

        data_points = api_get("/data-points", {"limit": 150})
        if data_points:
            df = pd.DataFrame(data_points)
            df["timestamp"] = pd.to_datetime(df["timestamp"])

            fig = go.Figure()

            # Normal points
            normal = df[~df["is_anomaly"]]
            fig.add_trace(go.Scatter(
                x=normal["timestamp"], y=normal["value"],
                mode="lines+markers",
                name="Normal",
                line=dict(color="#00e5ff", width=1.5),
                marker=dict(size=4, color="#00e5ff"),
            ))

            # Anomalous points
            anomalous = df[df["is_anomaly"]]
            if not anomalous.empty:
                fig.add_trace(go.Scatter(
                    x=anomalous["timestamp"], y=anomalous["value"],
                    mode="markers",
                    name="Anomaly",
                    marker=dict(size=12, color="#ff1744", symbol="x",
                                line=dict(width=2, color="white")),
                ))

            fig.update_layout(
                template="plotly_dark",
                plot_bgcolor="#0a0a1a",
                paper_bgcolor="#0a0a1a",
                height=350,
                margin=dict(l=0, r=0, t=10, b=0),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                xaxis=dict(gridcolor="#1a1a3e"),
                yaxis=dict(gridcolor="#1a1a3e"),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No data yet. Run a simulation to generate data.")

    with col_alerts:
        st.subheader("🚨 Recent Alerts")
        alerts = api_get("/alerts", {"limit": 10, "resolved": "false"})
        if alerts:
            for a in alerts[:8]:
                sev = a["severity"]
                color = {"CRITICAL": "#ff1744", "HIGH": "#ff6d00",
                         "MEDIUM": "#ffc107", "LOW": "#69f0ae"}.get(sev, "#aaa")
                st.markdown(
                    f'<div class="alert-box" style="border-left-color:{color}">'
                    f'<b style="color:{color}">[{sev}]</b> {a["title"]}<br>'
                    f'<small style="color:#888">{a["timestamp"][:19]}</small>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.success("✅ No active alerts")

    st.divider()

    # Severity breakdown pie
    if stats:
        sev_data = stats["severity_breakdown"]
        if sum(sev_data.values()) > 0:
            col_pie, col_bar = st.columns(2)

            with col_pie:
                st.subheader("Severity Breakdown")
                fig_pie = go.Figure(go.Pie(
                    labels=list(sev_data.keys()),
                    values=list(sev_data.values()),
                    hole=0.5,
                    marker_colors=["#69f0ae", "#ffc107", "#ff6d00", "#ff1744"],
                ))
                fig_pie.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#0a0a1a",
                    height=280,
                    margin=dict(l=0, r=0, t=10, b=0),
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            with col_bar:
                st.subheader("Anomaly Counts by Severity")
                fig_bar = go.Figure(go.Bar(
                    x=list(sev_data.keys()),
                    y=list(sev_data.values()),
                    marker_color=["#69f0ae", "#ffc107", "#ff6d00", "#ff1744"],
                    text=list(sev_data.values()),
                    textposition="outside",
                ))
                fig_bar.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#0a0a1a",
                    height=280,
                    margin=dict(l=0, r=0, t=10, b=0),
                )
                st.plotly_chart(fig_bar, use_container_width=True)

    # Auto-refresh
    if st.button("🔄 Refresh Dashboard"):
        st.rerun()


# ═══ PAGE: DETECT ANOMALY ═══════════════════════════════════════════════════════

elif page == "🔍 Detect Anomaly":
    st.title("🔍 Single Point Anomaly Detection")
    st.markdown("Enter feature values to run through the **4-agent pipeline** in real time.")

    with st.form("detect_form"):
        st.subheader("Input Features")
        c1, c2 = st.columns(2)
        with c1:
            source     = st.text_input("Source Node", "server-01")
            cpu_pct    = st.slider("CPU Usage (%)", 0.0, 200.0, 45.0)
            mem_pct    = st.slider("Memory Usage (%)", 0.0, 100.0, 60.0)
        with c2:
            net_mbps   = st.number_input("Network Throughput (Mbps)", 0.0, 2000.0, 200.0)
            txn_amount = st.number_input("Transaction Amount ($)", 0.0, 10000.0, 500.0)
            latency_ms = st.number_input("Latency (ms)", 0.0, 5000.0, 80.0)

        submitted = st.form_submit_button("🚀 Run Agent Pipeline")

    if submitted:
        payload = {
            "source": source,
            "value":  cpu_pct,
            "features": {
                "cpu_pct":    cpu_pct,
                "mem_pct":    mem_pct,
                "net_mbps":   net_mbps,
                "txn_amount": txn_amount,
                "latency_ms": latency_ms,
            }
        }

        with st.spinner("🤖 Running multi-agent pipeline..."):
            result = api_post("/detect", payload)

        if result:
            st.divider()
            # Result header
            if result["is_anomaly"]:
                sev = result["severity"]
                color_map = {"LOW": "🟡", "MEDIUM": "🟠", "HIGH": "🔴", "CRITICAL": "💥"}
                st.error(f"{color_map.get(sev, '⚠️')} **ANOMALY DETECTED** — Severity: **{sev}**")
            else:
                st.success("✅ **Normal** — No anomaly detected")

            # Metrics
            m1, m2, m3 = st.columns(3)
            m1.metric("Anomaly Score", f"{result['anomaly_score']:.4f}")
            m2.metric("Detection Method", result["detection_method"])
            m3.metric("Anomaly Type", result.get("anomaly_type") or "N/A")

            if result["is_anomaly"]:
                st.divider()
                tab1, tab2, tab3 = st.tabs(["🧠 Explanation", "🔍 Root Cause", "🚨 Alert"])

                with tab1:
                    st.markdown("### Explanation (by Explanation Agent)")
                    st.code(result.get("explanation", "N/A"), language=None)

                with tab2:
                    st.markdown("### Root Cause Hypothesis")
                    st.warning(result.get("root_cause", "N/A"))

                with tab3:
                    st.markdown("### Alert Generated")
                    st.markdown(f"**{result.get('alert_title', '')}**")
                    st.info(result.get("alert_summary", ""))


# ═══ PAGE: UPLOAD CSV ═══════════════════════════════════════════════════════════

elif page == "📁 Upload CSV":
    st.title("📁 Bulk CSV Upload & Detection")
    st.markdown("Upload a CSV file with columns: `cpu_pct`, `mem_pct`, `net_mbps`, `txn_amount`, `latency_ms`")

    # Download sample CSV button
    col_dl, _ = st.columns([1, 3])
    with col_dl:
        if st.button("📥 Generate Sample CSV"):
            from backend.utils.data_generator import generate_csv_dataset
            path = generate_csv_dataset(n_rows=200, filepath="data/sample_data.csv")
            with open(path, "rb") as f:
                st.download_button("⬇️ Download sample_data.csv", f, "sample_data.csv", "text/csv")

    uploaded = st.file_uploader("Choose CSV file", type=["csv"])

    if uploaded:
        with st.spinner("📊 Running batch detection..."):
            result = requests.post(
                f"{API_BASE}/upload",
                files={"file": (uploaded.name, uploaded.getvalue(), "text/csv")},
                timeout=30,
            )
            if result.status_code == 200:
                data = result.json()
                st.success(data["message"])
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total Rows", data["total_rows"])
                c2.metric("Anomalies", data["anomalies_found"])
                c3.metric("Anomaly Rate", f"{data['anomaly_rate']}%")
                c4.metric("Critical", data["severity_counts"].get("CRITICAL", 0))

                # Show severity breakdown
                sev = data["severity_counts"]
                fig = go.Figure(go.Bar(
                    x=list(sev.keys()), y=list(sev.values()),
                    marker_color=["#69f0ae", "#ffc107", "#ff6d00", "#ff1744"],
                ))
                fig.update_layout(template="plotly_dark", paper_bgcolor="#0a0a1a",
                                  height=250, title="Anomalies by Severity")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.error(f"Upload failed: {result.text}")


# ═══ PAGE: ALERTS ══════════════════════════════════════════════════════════════

elif page == "🚨 Alerts":
    st.title("🚨 Alert Management")

    col_filter, col_btn = st.columns([3, 1])
    with col_filter:
        show_resolved = st.selectbox("Filter", ["All", "Unresolved", "Resolved"])
    with col_btn:
        if st.button("🔄 Refresh"):
            st.rerun()

    resolved_param = None
    if show_resolved == "Unresolved":
        resolved_param = "false"
    elif show_resolved == "Resolved":
        resolved_param = "true"

    alerts = api_get("/alerts", {"limit": 100, **({"resolved": resolved_param} if resolved_param else {})})

    if alerts:
        for alert in alerts:
            sev = alert["severity"]
            color = {"CRITICAL": "#ff1744", "HIGH": "#ff6d00",
                     "MEDIUM": "#ffc107", "LOW": "#69f0ae"}.get(sev, "#aaa")
            resolved_badge = "✅ Resolved" if alert["resolved"] else "🔴 Active"

            with st.expander(f"{resolved_badge} | [{sev}] {alert['title'][:80]}"):
                st.markdown(f"**Time:** {alert['timestamp'][:19]}")
                st.markdown(f"**Summary:** {alert.get('summary', 'N/A')}")
                if not alert["resolved"]:
                    if st.button("✅ Mark Resolved", key=f"resolve_{alert['id']}"):
                        r = requests.patch(f"{API_BASE}/alerts/{alert['id']}/resolve", timeout=5)
                        if r.status_code == 200:
                            st.success("Alert resolved!")
                            st.rerun()
    else:
        st.info("No alerts found.")


# ═══ PAGE: ANALYTICS ══════════════════════════════════════════════════════════

elif page == "📈 Analytics":
    st.title("📈 Anomaly Analytics")

    anomalies = api_get("/anomalies", {"limit": 500})
    if anomalies:
        df = pd.DataFrame(anomalies)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["hour"] = df["timestamp"].dt.hour

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Anomaly Type Distribution")
            type_counts = df["anomaly_type"].value_counts()
            fig = px.pie(values=type_counts.values, names=type_counts.index,
                         color_discrete_sequence=px.colors.qualitative.Dark24)
            fig.update_layout(template="plotly_dark", paper_bgcolor="#0a0a1a", height=300)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Anomalies by Hour of Day")
            hour_counts = df["hour"].value_counts().sort_index()
            fig = go.Figure(go.Bar(
                x=hour_counts.index, y=hour_counts.values,
                marker_color="#6200ea",
            ))
            fig.update_layout(template="plotly_dark", paper_bgcolor="#0a0a1a",
                               height=300, xaxis_title="Hour", yaxis_title="Count")
            st.plotly_chart(fig, use_container_width=True)

        # Score distribution
        st.subheader("Anomaly Score Distribution")
        fig_hist = px.histogram(df, x="score", color="severity",
                                color_discrete_map={"LOW":"#69f0ae","MEDIUM":"#ffc107",
                                                    "HIGH":"#ff6d00","CRITICAL":"#ff1744"},
                                nbins=30, barmode="overlay")
        fig_hist.update_layout(template="plotly_dark", paper_bgcolor="#0a0a1a", height=300)
        st.plotly_chart(fig_hist, use_container_width=True)

        # Raw table
        st.subheader("Anomaly Records")
        st.dataframe(
            df[["timestamp", "anomaly_type", "severity", "score", "root_cause"]]
            .sort_values("timestamp", ascending=False)
            .head(50),
            use_container_width=True,
        )
    else:
        st.info("No anomaly data yet. Run a simulation or upload data first.")


# ═══ PAGE: SETTINGS ═══════════════════════════════════════════════════════════

elif page == "⚙️ Settings":
    st.title("⚙️ Settings & Controls")

    st.subheader("🔧 Model Training")
    st.markdown("Train all ML models on fresh synthetic baseline data.")
    if st.button("🚀 Train All Models"):
        with st.spinner("Training models..."):
            result = api_post("/train")
        if result:
            st.success(result.get("message", "Models trained!"))

    st.divider()
    st.subheader("🎲 Data Simulation")
    st.markdown("Generate and process N synthetic data points to populate the database.")

    n_sim = st.slider("Number of data points", 10, 500, 100)
    if st.button("▶️ Run Simulation"):
        with st.spinner(f"Simulating {n_sim} data points..."):
            result = requests.post(
                f"{API_BASE}/simulate/batch",
                params={"n": n_sim}, timeout=120
            )
            if result.status_code == 200:
                data = result.json()
                st.success(data["message"])
                col1, col2, col3 = st.columns(3)
                col1.metric("Processed", data["processed"])
                col2.metric("Anomalies", data["anomalies"])
                col3.metric("Rate", f"{data['anomaly_rate']}%")
            else:
                st.error(f"Simulation failed: {result.text}")

    st.divider()
    st.subheader("📡 WebSocket Stream")
    st.markdown("""
    Connect to the real-time stream in your browser or use the sample Python client:
    ```python
    import asyncio, websockets, json

    async def watch():
        uri = "ws://localhost:8000/ws/stream"
        async with websockets.connect(uri) as ws:
            while True:
                msg = await ws.recv()
                data = json.loads(msg)
                if data["is_anomaly"]:
                    print(f"🚨 ANOMALY: {data['alert_title']}")
                else:
                    print(f"✅ Normal | cpu={data['features']['cpu_pct']:.1f}%")

    asyncio.run(watch())
    ```
    """)
