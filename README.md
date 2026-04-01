# IoT Predictive Maintenance System (PDMS)
**Development of an Internet of Things Enabled Predictive Maintenance System for Small Scale Rotary Machines**

> **Author:** AGWUNGWU JOSEPH ECHE | BHU/22/04/05/0066
> **Supervisor:** Dr. Adamu S. Usman
> **Institution:** Bingham University, Karu – Dept. of Computer Science

---

## Project Structure

```
pdms/
├── firmware/
│   └── esp32_sensor_node.ino     ← Arduino sketch for ESP32
├── ml_engine/
│   └── pdms_engine.py            ← Python ML engine + Flask API
├── dashboard/
│   └── templates/
│       └── index.html            ← Web dashboard UI
├── data/
│   └── sensor_log.csv            ← Auto-generated live log
├── requirements.txt
└── README.md
```

---

## Hardware Bill of Materials

| Component | Model | Purpose |
|---|---|---|
| Microcontroller | ESP32 Dev Module | Edge processing + Wi-Fi + MQTT |
| Vibration Sensor | SW-420 | Detect mechanical vibration events |
| Temperature Sensor | DS18B20 | 1-Wire digital thermometer |
| Speed Sensor | IR Tachometer Module | Count RPM pulses |
| Motor (test subject) | Small DC Motor (5V–12V) | The monitored rotary machine |
| Resistor | 4.7kΩ | DS18B20 pull-up resistor |
| Breadboard + Jumper Wires | — | Prototyping |

---

## Wiring Diagram

```
ESP32 GPIO 4   ──[4.7kΩ to 3.3V]── DS18B20 DATA (yellow wire)
ESP32 3.3V     ──────────────────── DS18B20 VCC  (red wire)
ESP32 GND      ──────────────────── DS18B20 GND  (black wire)

ESP32 GPIO 34  ──── SW-420 DO  (digital output)
ESP32 GPIO 35  ──── SW-420 AO  (analog output)
ESP32 3.3V     ──── SW-420 VCC
ESP32 GND      ──── SW-420 GND

ESP32 GPIO 18  ──── IR Sensor OUT (interrupt pin)
ESP32 3.3V     ──── IR Sensor VCC
ESP32 GND      ──── IR Sensor GND

Motor ─── connected to separate 5V/12V supply (NOT from ESP32 3.3V pin)
```

---

## Setup & Running

### Step 1 – Flash the ESP32 Firmware

1. Install [Arduino IDE](https://www.arduino.cc/en/software)
2. Install ESP32 board support via Board Manager
3. Install libraries: `PubSubClient`, `DallasTemperature`, `OneWire`, `ArduinoJson`
4. Open `firmware/esp32_sensor_node.ino`
5. Edit `WIFI_SSID`, `WIFI_PASSWORD`, and `MQTT_BROKER` (your PC's IP address)
6. Upload to ESP32

### Step 2 – Install MQTT Broker (on your PC)

```bash
# Ubuntu/Debian
sudo apt install mosquitto mosquitto-clients
sudo systemctl start mosquitto

# Windows: download from https://mosquitto.org/download/
```

### Step 3 – Install Python Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 – Run the ML Engine + Dashboard

**With real ESP32 hardware:**
```bash
cd ml_engine
python pdms_engine.py
```

**Without hardware (simulation mode – for testing/demo):**
```bash
cd ml_engine
python pdms_engine.py --simulate
```

### Step 5 – Open the Dashboard

Open your browser and navigate to: **http://localhost:5000**

---

## How It Works

```
[DC Motor]
    │
    ├── SW-420 Vibration Sensor ──┐
    ├── DS18B20 Temperature     ──┤── ESP32 ──[MQTT over Wi-Fi]──► Python Engine
    └── IR Speed Sensor (RPM)   ──┘                                      │
                                                              ┌───────────┴────────────┐
                                                              │  1. Preprocessing      │
                                                              │  2. Threshold Check    │
                                                              │  3. KNN Classification │
                                                              │  4. Alert Generation   │
                                                              │  5. CSV Logging        │
                                                              └───────────┬────────────┘
                                                                          │
                                                                   Flask REST API
                                                                          │
                                                                   Web Dashboard
                                                            (Live charts, alerts, metrics)
```

---

## Machine Learning Details

- **Algorithm:** K-Nearest Neighbors (KNN), k=5, Euclidean distance, distance-weighted
- **Features:** `temperature_c`, `vib_intensity`, `rpm`
- **Labels:** `0 = HEALTHY`, `1 = FAULTY`
- **Train/Test Split:** 70% / 30%
- **Normalization:** StandardScaler (Z-score normalization)
- **Fault types modelled:** Bearing wear, Thermal overload, Motor stall

**Threshold rules (applied before KNN):**
| Sensor | Warning | Fault |
|---|---|---|
| Temperature | ≥ 60°C | ≥ 75°C |
| Vibration (raw ADC) | ≥ 1500 | ≥ 2800 |
| RPM (low) | — | < 800 RPM |
| RPM (high) | — | > 3500 RPM |

---

## API Endpoints

| Endpoint | Description |
|---|---|
| `GET /` | Live dashboard UI |
| `GET /api/latest` | Most recent sensor reading + classification |
| `GET /api/history` | Last 200 readings (ring buffer) |
| `GET /api/metrics` | KNN model evaluation metrics |
| `GET /api/status_summary` | Count of HEALTHY / WARNING / FAULTY |
| `GET /api/health` | System health check |

---

## Evaluation Metrics

The system is evaluated using:
- **Accuracy** – overall correct classifications
- **Precision** – avoiding false alarms
- **Recall (Sensitivity)** – catching every real fault
- **F1-Score** – balance of precision and recall
- **Confusion Matrix** – breakdown of TP, TN, FP, FN

---

*Bingham University, Karu, Nasarawa State, Nigeria · January 2025*
