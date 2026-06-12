# BENAX — AI-Powered Single-Speaker Face Recognition & Camera Tracking

Integrated assessment system: enroll one speaker, lock onto that identity in real time, track horizontal position, and drive a servo-mounted camera via **MQTT** on **ESP32** (signal pin **D13 / GPIO 13**).

## System Architecture

```mermaid
flowchart LR
    CAM[USB Camera] --> PC[PC Vision Node]
    PC -->|ArcFace + Haar/FaceMesh| REC[Single-Speaker Lock]
    REC --> TRK[Track horizontal error]
    TRK --> CMD[Motor commands]
    CMD -->|MQTT publish| BRK[Mosquitto Broker]
    BRK -->|MQTT subscribe| ESP[ESP32 + Servo D13]
    PC --> LOG[CSV Evidence Log]
    BRK --> DASH[Web Dashboard optional]
```

### Recognize → Track → Command Pipeline

```mermaid
flowchart TD
    A[Capture frame] --> B[Detect all faces]
    B --> C[Align 112x112 + ArcFace embed]
    C --> D{Match enrolled speaker?}
    D -->|Yes| E[LOCKED — track bbox center]
    D -->|No| F[Ignore other faces]
    E --> G{cx vs frame center}
    G -->|left of deadband| H[MOVED_LEFT]
    G -->|right of deadband| I[MOVED_RIGHT]
    G -->|in deadband| J[CENTERED / STOPPED]
    D -->|Speaker lost| K[OUT_OF_FRAME / SCAN]
    H --> L[Publish MQTT JSON]
    I --> L
    J --> L
    K --> L
    L --> M[ESP32 moves servo on D13]
    L --> N[CSV evidence log]
```

## Hardware Wiring (ESP32)

| Servo wire | Connect to |
|------------|------------|
| Signal (orange/yellow) | **D13 (GPIO 13)** |
| VCC (red) | **5V external supply** |
| GND (black/brown) | **GND (common with ESP32 GND)** |

> Use a separate 5V supply for the servo. Do not draw servo current from the ESP32 3.3V pin.

## Project Structure

```
face-mqtt-servo-v2/
├── src/
│   ├── enroll.py          # Activity 1 — speaker enrollment (10–30 samples)
│   ├── recognize.py       # Multi-face recognition demo
│   ├── face_locking.py    # Activity 2 — single-identity speaker lock
│   ├── tracker.py         # Activity 3 — error → motor commands
│   ├── vision_node.py     # Main integrated pipeline + MQTT publisher
│   ├── evidence_log.py    # Activity 5 — CSV operational evidence
│   └── config.py          # Team ID, thresholds, broker defaults
├── esp32/vision_servo/
│   └── vision_servo.ino   # Activity 4 — ESP32 MQTT subscriber + servo
├── data/db/               # Enrolled speaker templates
├── logs/                  # Session CSV evidence files
└── models/
    └── embedder_arcface.onnx
```

## Quick Start (Exam Demo)

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

Place `embedder_arcface.onnx` in `models/` if not already present.

The face landmarker model (`models/face_landmarker.task`, ~3.6 MB) is required for accurate full-face detection on Python 3.13. If missing:

```bash
curl -L -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

### 2. Choose the correct camera

List available cameras (built-in vs USB FalconEye):

```bash
python -m src.camera --list-cameras
```

Preview a specific index:

```bash
python -m src.camera --camera 1
```

Auto-select prefers **USB/external** cameras over built-in laptop webcams when both are connected.

### 3. Start MQTT broker (PC)

```bash
mosquitto -c mosquitto.conf
```

### 4. Enroll the main speaker (Activity 1)

```bash
python -m src.enroll --name speaker --camera 1
```

> **Important:** If you enrolled before the face-landmarker fix, re-enroll now — old templates may have captured mouth-only crops from Haar fallback.

- Capture **10–30** samples: slight head turns, different expressions
- Press **SPACE** to capture, **a** for auto-capture, **s** to save
- Template stored in `data/db/face_db.npz`

### 5. Flash ESP32 (Activity 4)

1. Open `esp32/vision_servo/vision_servo.ino` in Arduino IDE
2. Install libraries: **PubSubClient**, **ESP32Servo**
3. Board: **ESP32 Dev Module**
4. Edit Wi-Fi SSID/password and `MQTT_SERVER` (your PC's LAN IP)
5. Upload firmware

Servo signal → **D13**. Power servo from **5V supply**.

### 6. Run vision node (Activities 2–3 + 5)

```bash
python -m src.vision_node --name speaker --broker 127.0.0.1 --camera 1
```

Or list cameras first:

```bash
python -m src.vision_node --list-cameras
python -m src.vision_node --name speaker --broker 127.0.0.1 --camera 0
```

For ESP32 on Wi-Fi, use your PC LAN IP instead of `127.0.0.1`:

```bash
python -m src.vision_node --name speaker --broker 192.168.1.100
```

Press **q** to quit. Evidence CSV written to `logs/session_<name>_<timestamp>.csv`.

### 7. Optional dashboard

```bash
cd backend && npm install && npm start
```

Open `http://localhost:8080`

## MQTT Topics & Commands

| Topic | Direction | Payload |
|-------|-----------|---------|
| `vision/benax/movement` | PC → ESP32 | JSON: `status`, `confidence`, `target`, `locked`, `timestamp` |
| `vision/benax/heartbeat` | Both | `{"node":"...", "status":"ONLINE"}` |

| Command | Meaning |
|---------|---------|
| `MOVED_LEFT` | Speaker left of center — rotate camera left |
| `MOVED_RIGHT` | Speaker right of center — rotate camera right |
| `CENTERED` | Speaker in deadband |
| `STOPPED` | Stable center hold |
| `OUT_OF_FRAME` | Locked speaker temporarily occluded |
| `SCAN` | Search sweep (no enrolled speaker visible) |

## Evidence Logging (Activity 5)

Each session creates `logs/session_<speaker>_<timestamp>.csv` with:

- Timestamp (ISO + Unix)
- Speaker ID
- Confidence score
- Lock state (`SEARCHING` / `LOCKED`)
- Motor command
- Normalized face center & error
- Face count in frame

Use this log plus live demo scenarios (multiple faces, occlusion, speaker moving across frame) as assessor evidence.

## Validation Scenarios

1. **Multiple faces** — enroll one person; others appear as Unknown (red box); only enrolled speaker gets green TARGET box and drives servo
2. **Occlusion** — briefly block speaker; system logs `OUT_OF_FRAME`, ESP enters scan; re-acquires when visible
3. **Cross-frame movement** — speaker walks left/right; commands alternate `MOVED_LEFT` / `MOVED_RIGHT` then `CENTERED`/`STOPPED`

## Configuration

Edit `src/config.py` for team ID, deadband, similarity threshold, and default broker.

Edit Wi-Fi / MQTT / servo pin in `esp32/vision_servo/vision_servo.ino` (servo pin fixed at **GPIO 13**).

## Standalone Module Tests

```bash
python -m src.recognize      # multi-face recognition demo
python -m src.face_locking --name speaker
python -m src.embed          # embedding visualization
```

## Notes

- **ESP32** (not ESP8266): firmware in `esp32/`, servo on **D13**
- Legacy ESP8266 sketches remain in `esp8266/` for reference only
- Python 3.10+, OpenCV, MediaPipe, ONNX Runtime, paho-mqtt
