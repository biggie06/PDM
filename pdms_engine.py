"""
============================================================
 PDMS - ML Analysis Engine
 IoT Predictive Maintenance System for Small Rotary Machines
 Author : AGWUNGWU JOSEPH ECHE | BHU/22/04/05/0066
 Supervisor : Dr. Adamu S. Usman | Bingham University, Karu
============================================================
"""

import json
import csv
import os
import time
import threading
import logging
from datetime import datetime
from collections import deque

import numpy as np
import pandas as pd
import paho.mqtt.client as mqtt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score, precision_score,
                              recall_score, f1_score)
from flask import Flask, jsonify, render_template
from flask_cors import CORS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
log = logging.getLogger("PDMS")

MQTT_BROKER    = "localhost"
MQTT_PORT      = 1883
MQTT_TOPIC_SUB = "pdms/motor/sensors"
MQTT_TOPIC_CMD = "pdms/motor/command"

TEMP_WARN_C     = 60.0
TEMP_CRITICAL_C = 75.0
VIB_CRITICAL    = 2800
RPM_MIN_NORMAL  = 100.0
RPM_MAX_NORMAL  = 2000.0

LOG_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "sensor_log.csv")
CSV_HEADERS = [
    "timestamp", "sample_id", "temperature_c", "vib_detected",
    "vib_intensity", "rpm", "status", "fault_reason", "wifi_rssi"
]

BUFFER_SIZE     = 200
data_buffer     = deque(maxlen=BUFFER_SIZE)
vibration_events = deque(maxlen=20)
model_ready     = False
knn_model       = None
scaler          = None
eval_metrics    = {}

app = Flask(__name__, template_folder=".", static_folder=".")
CORS(app)


def generate_training_data(n_healthy: int = 800, n_faulty: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(42)

    healthy = pd.DataFrame({
        "temperature_c": rng.normal(32.0, 3.0, n_healthy).clip(25, 45),
        "vib_intensity": rng.normal(0, 100, n_healthy).clip(0, 500).astype(int),
        "rpm":           rng.normal(400, 100, n_healthy).clip(100, 800),
        "label":         0
    })

    n_each = n_faulty // 3

    bearing_fault = pd.DataFrame({
        "temperature_c": rng.normal(55.0, 5.0, n_each).clip(45, 72),
        "vib_intensity": rng.normal(3000, 300, n_each).clip(2000, 4095).astype(int),
        "rpm":           rng.normal(200, 100, n_each).clip(0, 300),
        "label":         1
    })

    thermal_fault = pd.DataFrame({
        "temperature_c": rng.normal(70.0, 5.0, n_each).clip(60, 90),
        "vib_intensity": rng.normal(1000, 250, n_each).clip(0, 2000).astype(int),
        "rpm":           rng.normal(150, 50, n_each).clip(0, 200),
        "label":         1
    })

    stall_fault = pd.DataFrame({
        "temperature_c": rng.normal(65.0, 6.0, n_each).clip(55, 85),
        "vib_intensity": rng.normal(500, 150, n_each).clip(0, 1000).astype(int),
        "rpm":           rng.normal(50, 30, n_each).clip(0, 100),
        "label":         1
    })

    df = pd.concat([healthy, bearing_fault, thermal_fault, stall_fault],
                   ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    log.info(f"[TRAINING DATA] Generated {len(df)} samples | Healthy={n_healthy}, Faulty={n_faulty}")
    return df


def train_knn_model():
    global knn_model, scaler, model_ready, eval_metrics

    log.info("[MODEL] Generating training data...")
    df = generate_training_data()

    X = df[["temperature_c", "vib_intensity", "rpm"]].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    log.info("[MODEL] Training KNN classifier (k=5)...")
    knn_model = KNeighborsClassifier(n_neighbors=5, metric="euclidean", weights="distance")
    knn_model.fit(X_train, y_train)

    y_pred = knn_model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    prec   = precision_score(y_test, y_pred, zero_division=0)
    rec    = recall_score(y_test, y_pred, zero_division=0)
    f1     = f1_score(y_test, y_pred, zero_division=0)
    cm     = confusion_matrix(y_test, y_pred).tolist()

    eval_metrics = {
        "accuracy":         round(acc  * 100, 2),
        "precision":        round(prec * 100, 2),
        "recall":           round(rec  * 100, 2),
        "f1_score":         round(f1   * 100, 2),
        "confusion_matrix": cm,
        "trained_at":       datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "train_samples":    len(X_train),
        "test_samples":     len(X_test),
    }

    log.info("[MODEL] ─── Evaluation Metrics ────────────────")
    log.info(f"[MODEL]  Accuracy  : {eval_metrics['accuracy']}%")
    log.info(f"[MODEL]  Precision : {eval_metrics['precision']}%")
    log.info(f"[MODEL]  Recall    : {eval_metrics['recall']}%")
    log.info(f"[MODEL]  F1-Score  : {eval_metrics['f1_score']}%")
    log.info(f"[MODEL]  Confusion Matrix: {cm}")
    log.info("[MODEL] ────────────────────────────────────────")
    log.info(f"\n{classification_report(y_test, y_pred, target_names=['HEALTHY','FAULTY'])}")

    model_ready = True
    log.info("[MODEL] KNN model is READY for live classification.")
    return eval_metrics


def classify_reading(temp: float, vib: int, rpm: float) -> tuple[str, str]:
    # ── Track vibration events ─────────────────────────────────
    vibration_events.append(1 if vib >= VIB_CRITICAL else 0)
    vib_rate = sum(vibration_events) / len(vibration_events) if vibration_events else 0

    # ── Hard safety thresholds ────────────────────────────────
    if temp >= TEMP_CRITICAL_C:
        return "FAULTY", f"CRITICAL: Temperature {temp:.1f}°C exceeds {TEMP_CRITICAL_C}°C limit"

    if vib_rate > 0.7 and rpm > 0:
        return "FAULTY", f"CRITICAL: Sustained vibration detected ({vib_rate:.0%} of readings)"

    if rpm < RPM_MIN_NORMAL and rpm > 0:
        return "FAULTY", f"FAULT: RPM {rpm:.0f} below minimum normal ({RPM_MIN_NORMAL})"

    if rpm > RPM_MAX_NORMAL:
        return "FAULTY", f"FAULT: RPM {rpm:.0f} above maximum normal ({RPM_MAX_NORMAL})"

    # ── Warning zone ──────────────────────────────────────────
    if temp >= TEMP_WARN_C:
        reason = [f"Temp={temp:.1f}°C (warn>{TEMP_WARN_C})"]
        if model_ready:
            X = scaler.transform([[temp, vib, rpm]])
            pred = knn_model.predict(X)[0]
            prob = knn_model.predict_proba(X)[0]
            if pred == 1:
                return "FAULTY", "KNN: " + ", ".join(reason) + f" [conf={prob[1]:.0%}]"
        return "WARNING", ", ".join(reason)

    # ── KNN classification ────────────────────────────────────
    if model_ready:
        X    = scaler.transform([[temp, vib, rpm]])
        pred = knn_model.predict(X)[0]
        prob = knn_model.predict_proba(X)[0]
        if pred == 1:
            return "FAULTY", f"KNN anomaly detected [confidence={prob[1]:.0%}]"

    return "HEALTHY", ""


def ensure_csv():
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    if not os.path.isfile(LOG_FILE):
        with open(LOG_FILE, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_HEADERS).writeheader()
        log.info(f"[CSV] Created log file: {LOG_FILE}")


def log_to_csv(record: dict):
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
        writer.writerow({k: record.get(k, "") for k in CSV_HEADERS})


def on_connect(client, userdata, flags, rc):
    if rc == 0:
        log.info(f"[MQTT] Connected to broker at {MQTT_BROKER}:{MQTT_PORT}")
        client.subscribe(MQTT_TOPIC_SUB)
        log.info(f"[MQTT] Subscribed to: {MQTT_TOPIC_SUB}")
    else:
        log.error(f"[MQTT] Connection failed (rc={rc})")


def on_message(client, userdata, msg):
    try:
        payload = json.loads(msg.payload.decode("utf-8"))
    except json.JSONDecodeError:
        log.warning("[MQTT] Could not parse payload – skipping")
        return

    temp  = float(payload.get("temperature_c", 0))
    vib   = int(payload.get("vib_intensity",   0))
    rpm   = float(payload.get("rpm",           0))
    ts    = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    status, reason = classify_reading(temp, vib, rpm)

    record = {
        "timestamp":     ts,
        "sample_id":     payload.get("sample_id", "?"),
        "temperature_c": round(temp, 2),
        "vib_detected":  payload.get("vib_detected", 0),
        "vib_intensity": vib,
        "rpm":           round(rpm, 1),
        "status":        status,
        "fault_reason":  reason,
        "wifi_rssi":     payload.get("wifi_rssi", 0),
    }

    if status == "FAULTY":
        log.warning(f"⚠️  FAULT DETECTED | {reason}")
    elif status == "WARNING":
        log.warning(f"⚡ WARNING | {reason}")
    else:
        log.info(f"✅ HEALTHY | Temp={temp:.1f}°C Vib={vib} RPM={rpm:.0f}")

    data_buffer.append(record)
    log_to_csv(record)


@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/latest")
def api_latest():
    if not data_buffer:
        return jsonify({"status": "NO_DATA", "message": "No readings yet"})
    return jsonify(list(data_buffer)[-1])

@app.route("/api/history")
def api_history():
    return jsonify(list(data_buffer))

@app.route("/api/metrics")
def api_metrics():
    return jsonify(eval_metrics)

@app.route("/api/status_summary")
def api_status_summary():
    counts = {"HEALTHY": 0, "WARNING": 0, "FAULTY": 0}
    for r in data_buffer:
        s = r.get("status", "HEALTHY")
        counts[s] = counts.get(s, 0) + 1
    counts["total"] = len(data_buffer)
    return jsonify(counts)

@app.route("/api/health")
def api_health():
    return jsonify({"model_ready": model_ready, "buffer_size": len(data_buffer)})


def run_simulator(mqtt_client_obj, interval: float = 0.8):
    log.info("[SIM] Hardware simulator started (no real ESP32 needed)")
    rng       = np.random.default_rng()
    sample_id = 0

    while True:
        phase_steps = [120, 30, 40, 60]
        if sample_id % sum(phase_steps) < phase_steps[0]:
            temp = rng.normal(32, 2)
            vib  = int(rng.normal(0, 50))
            rpm  = rng.normal(400, 50)
        elif sample_id % sum(phase_steps) < sum(phase_steps[:2]):
            progress = ((sample_id % sum(phase_steps)) - phase_steps[0]) / phase_steps[1]
            temp = rng.normal(32 + 40 * progress, 2)
            vib  = int(rng.normal(0 + 3000 * progress, 200))
            rpm  = rng.normal(400 - 300 * progress, 50)
        elif sample_id % sum(phase_steps) < sum(phase_steps[:3]):
            temp = rng.normal(70, 3)
            vib  = int(rng.normal(3000, 200))
            rpm  = rng.normal(80, 20)
        else:
            progress = ((sample_id % sum(phase_steps)) - sum(phase_steps[:3])) / phase_steps[3]
            temp = rng.normal(70 - 38 * progress, 2)
            vib  = int(rng.normal(3000 - 3000 * progress, 200))
            rpm  = rng.normal(80 + 320 * progress, 30)

        payload = json.dumps({
            "device_id":     "SIM_NODE_01",
            "sample_id":     sample_id,
            "timestamp_ms":  int(time.time() * 1000),
            "temperature_c": round(float(np.clip(temp, 20, 95)), 2),
            "vib_detected":  1 if vib > 2800 else 0,
            "vib_intensity": int(np.clip(vib, 0, 4095)),
            "rpm":           round(float(np.clip(rpm, 0, 2000)), 1),
            "wifi_rssi":     -55
        })

        mqtt_client_obj.publish(MQTT_TOPIC_SUB, payload)
        sample_id += 1
        time.sleep(interval)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="PDMS ML Engine")
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--host",    default="0.0.0.0")
    parser.add_argument("--port",    default=5000, type=int)
    args = parser.parse_args()

    ensure_csv()
    train_knn_model()

    mqtt_c = mqtt.Client(client_id="PDMS_Python_Engine")
    mqtt_c.on_connect = on_connect
    mqtt_c.on_message = on_message

    try:
        mqtt_c.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
    except ConnectionRefusedError:
        log.error("[MQTT] Cannot connect to broker – is Mosquitto running?")
        if not args.simulate:
            log.error("Run with --simulate flag to test without MQTT broker.")
            exit(1)

    mqtt_c.loop_start()

    if args.simulate:
        sim_thread = threading.Thread(target=run_simulator, args=(mqtt_c,), daemon=True)
        sim_thread.start()

    log.info(f"[FLASK] Starting dashboard on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, use_reloader=False)