"""
ws_client.py - Sample WebSocket client to test the real-time stream.
Run: python scripts/ws_client.py
"""

import asyncio
import json
import websockets
from datetime import datetime

WS_URL = "ws://localhost:8000/ws/stream"

SEVERITY_COLOR = {
    "CRITICAL": "\033[91m",   # Red
    "HIGH":     "\033[93m",   # Yellow
    "MEDIUM":   "\033[33m",   # Dark Yellow
    "LOW":      "\033[32m",   # Green
}
RESET = "\033[0m"
BOLD  = "\033[1m"


async def stream_watch():
    print(f"\n{BOLD}🔗 Connecting to {WS_URL}...{RESET}\n")
    print("─" * 70)
    print(f"{'Timestamp':<22} {'Source':<12} {'CPU%':>6} {'MEM%':>6} {'Status'}")
    print("─" * 70)

    async with websockets.connect(WS_URL) as ws:
        count = 0
        anomaly_count = 0
        while True:
            msg = await ws.recv()
            data = json.loads(msg)
            count += 1

            ts      = data["timestamp"][:19]
            source  = data.get("source", "N/A")[:12]
            cpu     = data["features"].get("cpu_pct", 0)
            mem     = data["features"].get("mem_pct", 0)
            is_anom = data["is_anomaly"]
            severity= data.get("severity", "LOW")

            if is_anom:
                anomaly_count += 1
                color = SEVERITY_COLOR.get(severity, "")
                status = f"{color}{BOLD}⚠ ANOMALY [{severity}]{RESET}"
                print(f"{ts:<22} {source:<12} {cpu:>6.1f} {mem:>6.1f} {status}")
                if data.get("alert_title"):
                    print(f"   └─ {data['alert_title']}")
                if data.get("root_cause"):
                    print(f"      Root cause: {data['root_cause'][:60]}...")
                print()
            else:
                print(f"{ts:<22} {source:<12} {cpu:>6.1f} {mem:>6.1f} ✅ Normal")

            # Print summary every 20 points
            if count % 20 == 0:
                rate = anomaly_count / count * 100
                print("─" * 70)
                print(f"  [{count} points processed | {anomaly_count} anomalies ({rate:.1f}%)]")
                print("─" * 70)


if __name__ == "__main__":
    try:
        asyncio.run(stream_watch())
    except KeyboardInterrupt:
        print("\n\n👋 Stream client stopped.")
