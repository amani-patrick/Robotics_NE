"""
vision_node.py — Main PC pipeline: enroll speaker lock → track → MQTT commands.

Recognize → Track → Command flow:
  1. Detect all faces (Haar + FaceMesh 5pt)
  2. Embed + match against enrolled speaker template (single-identity lock)
  3. Compute horizontal tracking error on locked speaker
  4. Publish MOVED_LEFT / MOVED_RIGHT / CENTERED / STOPPED / OUT_OF_FRAME / SCAN

Run:
  python -m src.vision_node --name speaker --broker 127.0.0.1
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path
from typing import Optional

from src.display_util import draw_hud, prepare_display, setup_display_window

import cv2

try:
    import paho.mqtt.client as mqtt
except Exception as e:
    mqtt = None
    _MQTT_IMPORT_ERROR = e

from src.config import (
    DEFAULT_BROKER,
    DEADBAND_HIGH,
    DEADBAND_LOW,
    DIST_THRESH,
    LOCK_FREEZE_SEC,
    LOST_CONFIRM_SEC,
    LOG_DIR,
    MODEL_PATH,
    MOVE_FRAMES,
    MOVE_HIGH,
    MOVE_LOW,
    MQTT_MIN_INTERVAL,
    MQTT_PORT,
    MQTT_PUBLISH_ON_CHANGE,
    PROCESS_EVERY_N,
    SMOOTH_ALPHA,
    STOP_FRAMES,
    TOPIC_HEARTBEAT,
    TOPIC_MOVEMENT,
)
from src.evidence_log import EvidenceLogger
from src.face_locking import FaceLockSystem, LockState
from src.haar_5pt import Haar5ptDetector
from src.recognize import ArcFaceEmbedderONNX, FaceDBMatcher, load_db_npz
from src.tracker import MotorCommand, TrackResult, TrackingController


from src.camera_util import list_cameras, open_camera

WINDOW_NAME = "BENAX Vision Node"


class VisionNode:
    def __init__(self, broker: str, port: int, target_name: str):
        if mqtt is None:
            raise RuntimeError(
                f"paho-mqtt import failed: {_MQTT_IMPORT_ERROR}\n"
                "Install with: pip install -r requirements.txt"
            )

        self.client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=f"pc_vision_{target_name}",
        )
        self.client.on_connect = self._on_connect
        self.client.connect(broker, port, 60)
        self.client.loop_start()

        print("[Vision] Loading face recognition models...")
        self.det = Haar5ptDetector(min_size=(70, 70), debug=False)
        self.embedder = ArcFaceEmbedderONNX(
            model_path=str(MODEL_PATH),
            input_size=(112, 112),
        )

        db_path = Path("data/db/face_db.npz")
        if not db_path.exists():
            print(f"ERROR: Face DB not found at {db_path}. Run: python -m src.enroll --name {target_name}")
            sys.exit(1)

        db = load_db_npz(db_path)
        if target_name not in db:
            matches = [k for k in db if target_name.lower() in k.lower()]
            if matches:
                print(f"[Vision] Using enrolled identity '{matches[0]}' for target '{target_name}'")
            else:
                print(f"WARNING: '{target_name}' not in DB. Available: {list(db.keys())}")

        self.matcher = FaceDBMatcher(db, dist_thresh=DIST_THRESH)
        self.system = FaceLockSystem(
            target_name,
            self.matcher,
            self.det,
            draw_ui=False,
            enable_actions=False,
        )
        self.tracker = TrackingController(
            deadband_low=DEADBAND_LOW,
            deadband_high=DEADBAND_HIGH,
            hold_move_low=MOVE_LOW,
            hold_move_high=MOVE_HIGH,
            smooth_alpha=SMOOTH_ALPHA,
            stop_frames=STOP_FRAMES,
            move_confirm_frames=MOVE_FRAMES,
        )
        self.evidence = EvidenceLogger(LOG_DIR, target_name)

        self.target_name = target_name
        self.running = True
        self.last_heartbeat = 0.0
        self.last_publish = 0.0
        self.snapshot_sent = False
        self.mqtt_topic = TOPIC_MOVEMENT
        self._last_track = None
        self._last_published_cmd: Optional[MotorCommand] = None
        self._last_display = None
        self._frame_i = 0
        self._bad_reads = 0
        self._prev_lock_state = LockState.SEARCHING
        self._freeze_until = 0.0
        self._last_face_seen = 0.0
        self.camera_index = None
        self.camera_width: Optional[int] = None
        self.camera_height: Optional[int] = None
        self.display_width = 1280
        self.display_height = 720

    def set_camera(self, index: Optional[int]) -> None:
        self.camera_index = index

    def set_resolution(
        self,
        width: Optional[int],
        height: Optional[int],
        display_width: int = 1280,
        display_height: int = 720,
    ) -> None:
        self.camera_width = width
        self.camera_height = height
        self.display_width = display_width
        self.display_height = display_height

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        print(f"[MQTT] Connected (rc={reason_code})")
        self._publish_heartbeat()

    def _publish(self, payload: dict) -> None:
        self.client.publish(self.mqtt_topic, json.dumps(payload))

    def _publish_heartbeat(self) -> None:
        self.client.publish(
            TOPIC_HEARTBEAT,
            json.dumps({"node": "pc_vision", "status": "ONLINE", "timestamp": time.time()}),
        )

    def _publish_movement(
        self,
        command: MotorCommand,
        confidence: float,
        locked: bool,
        face_crop=None,
    ) -> None:
        payload = {
            "status": command.value,
            "confidence": round(confidence, 4),
            "target": self.target_name,
            "locked": locked,
            "timestamp": time.time(),
        }
        if face_crop is not None:
            ok, buffer = cv2.imencode(".jpg", face_crop, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                payload["face_image"] = base64.b64encode(buffer).decode("utf-8")
        self._publish(payload)
        print(f"[MQTT] {command.value} conf={confidence:.2f} locked={locked}")

    def _should_publish(self, cmd: MotorCommand, now: float) -> bool:
        if self._last_published_cmd != cmd:
            return True
        # Keep nudging servo while face is off-center (one step per interval)
        if cmd in (MotorCommand.MOVED_LEFT, MotorCommand.MOVED_RIGHT):
            return now - self.last_publish >= MQTT_MIN_INTERVAL
        if not MQTT_PUBLISH_ON_CHANGE:
            return now - self.last_publish >= MQTT_MIN_INTERVAL
        # HOLD / SCAN: occasional keepalive only
        return now - self.last_publish >= max(MQTT_MIN_INTERVAL, 2.0)

    def _resolve_command(self, lock_state: LockState, target_face, frame_w: int):
        """
        Lock → freeze STOPPED (no MOVED_* alignment).
        Only resume scan after LOST_CONFIRM_SEC without seeing the speaker.
        """
        now = time.time()
        stopped = TrackResult(MotorCommand.STOPPED, None, None)

        if lock_state == LockState.SEARCHING:
            self.tracker.reset_smooth()
            self._last_track = None
            self._freeze_until = 0.0
            self._last_face_seen = 0.0
            self._prev_lock_state = lock_state
            return self.tracker.scan()

        if lock_state == LockState.LOCKED:
            if target_face is not None:
                self._last_face_seen = now
                if self._prev_lock_state == LockState.SEARCHING:
                    self._freeze_until = now + LOCK_FREEZE_SEC
                    print(f"[Vision] LOCKED — freezing {LOCK_FREEZE_SEC:.0f}s (no pan)")

            self._prev_lock_state = lock_state

            # Freeze window or grace period — always hold position
            if now < self._freeze_until:
                self._last_track = stopped
                return stopped
            if target_face is not None:
                self._last_track = stopped
                return stopped
            if self._last_face_seen > 0 and (now - self._last_face_seen) < LOST_CONFIRM_SEC:
                self._last_track = stopped
                return stopped

            print(f"[Vision] Speaker lost for {LOST_CONFIRM_SEC:.1f}s — resume scan")
            self._last_track = None
            self._freeze_until = 0.0
            return self.tracker.out_of_frame()

        self._prev_lock_state = lock_state
        return self.tracker.scan()

    def run(self) -> None:
        cap = open_camera(
            index=self.camera_index,
            width=self.camera_width,
            height=self.camera_height,
        )
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        min_face = max(24, min(70, min(frame_w, frame_h) // 3))
        self.det.min_size = (min_face, min_face)

        setup_display_window(WINDOW_NAME, self.display_width, self.display_height)
        print(f"[Vision] Tracking speaker: {self.target_name}")
        print(f"[Vision] Publishing to {TOPIC_MOVEMENT}")
        print(f"[Vision] MQTT throttle: {MQTT_MIN_INTERVAL}s | process every {PROCESS_EVERY_N} frame(s)")
        print(f"[Vision] Lock freeze: {LOCK_FREEZE_SEC}s | lost confirm: {LOST_CONFIRM_SEC}s | no pan while locked")

        try:
            while self.running:
                ok, frame = cap.read()
                if not ok:
                    self._bad_reads += 1
                    if self._bad_reads > 30:
                        print("[Vision] Camera read failed repeatedly — check USB cable / close other apps")
                        break
                    time.sleep(0.02)
                    continue
                self._bad_reads = 0

                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                self._frame_i += 1

                if self._frame_i % PROCESS_EVERY_N != 0 and self._last_display is not None:
                    cv2.imshow(WINDOW_NAME, self._last_display)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    continue

                vis, target_face, lock_state = self.system.process_frame(frame, self.embedder)
                track = self._resolve_command(lock_state, target_face, w)
                cmd = track.command
                confidence = self.system.last_similarity
                locked = lock_state == LockState.LOCKED
                face_crop = None

                if lock_state == LockState.SEARCHING:
                    self.snapshot_sent = False
                    if self.system.last_faces:
                        f = self.system.last_faces[0]
                        pad = 20
                        face_crop = frame[
                            max(0, f.y1 - pad) : min(h, f.y2 + pad),
                            max(0, f.x1 - pad) : min(w, f.x2 + pad),
                        ]
                elif target_face and not self.snapshot_sent:
                    f = target_face
                    pad = 20
                    face_crop = frame[
                        max(0, f.y1 - pad) : min(h, f.y2 + pad),
                        max(0, f.x1 - pad) : min(w, f.x2 + pad),
                    ]
                    self.snapshot_sent = True

                lock_label = lock_state.name
                self.evidence.log(
                    speaker_id=self.target_name,
                    confidence=confidence,
                    lock_state=lock_label,
                    motor_command=cmd.value,
                    cx_norm=track.cx_norm,
                    error_norm=track.error_norm,
                    faces_detected=len(self.system.last_faces),
                    force=(lock_state == LockState.SEARCHING),
                )

                now = time.time()
                if self._should_publish(cmd, now):
                    self._publish_movement(cmd, confidence, locked, face_crop)
                    self.last_publish = now
                    self._last_published_cmd = cmd

                if now - self.last_heartbeat > 5.0:
                    self._publish_heartbeat()
                    self.last_heartbeat = now

                if lock_state == LockState.LOCKED:
                    overlay = [
                        f"SPEAKER: {self.target_name}",
                        "STATE: LOCKED",
                        f"CONF: {confidence:.2f}",
                    ]
                else:
                    overlay = [
                        f"SPEAKER: {self.target_name}",
                        "STATE: SEARCHING",
                        f"CONF: {confidence:.2f}",
                    ]

                display = prepare_display(vis)
                draw_hud(display, overlay)
                self._last_display = display
                cv2.imshow(WINDOW_NAME, display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.evidence.close()
            self.client.loop_stop()
            print("[Vision] Stopped.")


def main():
    parser = argparse.ArgumentParser(description="Single-speaker face tracking + MQTT servo control")
    parser.add_argument("--broker", type=str, default=DEFAULT_BROKER, help="MQTT broker IP/hostname")
    parser.add_argument("--port", type=int, default=MQTT_PORT)
    parser.add_argument("--name", type=str, required=True, help="Enrolled speaker name to lock onto")
    parser.add_argument("--camera", type=int, default=None, help="Camera index (see --list-cameras)")
    parser.add_argument("--width", type=int, default=None, help="Capture width (default: camera native, max 640)")
    parser.add_argument("--height", type=int, default=None, help="Capture height (default: camera native, max 480)")
    parser.add_argument("--display-width", type=int, default=1280, help="Initial preview window width")
    parser.add_argument("--display-height", type=int, default=720, help="Initial preview window height")
    parser.add_argument("--list-cameras", action="store_true", help="List available cameras and exit")
    args = parser.parse_args()

    if args.list_cameras:
        list_cameras()
        return

    node = VisionNode(args.broker, args.port, args.name)
    node.set_camera(args.camera)
    node.set_resolution(args.width, args.height, args.display_width, args.display_height)
    node.run()


if __name__ == "__main__":
    main()
