"""
Shared configuration for the BENAX single-speaker tracking system.
Edit TEAM_ID, WiFi, and broker settings here or override via CLI flags.
"""

from pathlib import Path

# --- Team / MQTT ---
TEAM_ID = "benax"
MQTT_PORT = 1883
DEFAULT_BROKER = "127.0.0.1"  # local Mosquitto; use PC LAN IP for ESP32 on Wi-Fi

TOPIC_MOVEMENT = f"vision/{TEAM_ID}/movement"
TOPIC_HEARTBEAT = f"vision/{TEAM_ID}/heartbeat"

# --- Recognition ---
DB_PATH = Path("data/db/face_db.npz")
MODEL_PATH = Path("models/embedder_arcface.onnx")
DIST_THRESH = 0.60

# --- Lock behaviour (exam: lock → freeze → confirm loss before scan) ---
LOCK_FREEZE_SEC = 4.0    # seconds frozen on STOPPED when speaker locked (no MOVED_*)
LOST_CONFIRM_SEC = 2.5   # seconds without face before OUT_OF_FRAME / resume scan
LOST_CMD_FRAMES = 60     # face_locking hysteresis frames (backup)

# Legacy align settings (disabled — MOVED_* causes latency overshoot on servo cam)
DEADBAND_LOW = 0.40
DEADBAND_HIGH = 0.60
MOVE_LOW = 0.33
MOVE_HIGH = 0.67
SMOOTH_ALPHA = 0.22
STOP_FRAMES = 20
MOVE_FRAMES = 6

# --- Vision node stability (i7 laptop / limited RAM) ---
MQTT_MIN_INTERVAL = 0.40   # seconds between identical commands (~2.5 Hz max)
MQTT_PUBLISH_ON_CHANGE = True
PROCESS_EVERY_N = 1          # every frame while tracking (reduces lock flicker)
CAMERA_BUFFERSIZE = 1        # reduce stale-frame glitches
MAX_CAPTURE_WIDTH = 640
MAX_CAPTURE_HEIGHT = 480

# --- Paths ---
LOG_DIR = Path("logs")
ENROLL_SAMPLES = 15
