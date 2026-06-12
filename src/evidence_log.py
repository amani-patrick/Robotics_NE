"""
Operational evidence logger for system validation (Activity 5).

Records speaker identity, confidence, timestamps, and motor commands to CSV.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Optional


class EvidenceLogger:
    FIELDS = [
        "timestamp_iso",
        "unix_ts",
        "speaker_id",
        "confidence",
        "lock_state",
        "motor_command",
        "cx_norm",
        "error_norm",
        "faces_detected",
    ]

    def __init__(self, log_dir: Path, speaker_id: str):
        log_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in speaker_id)
        self.path = log_dir / f"session_{safe}_{ts}.csv"
        self._last_cmd: Optional[str] = None
        self._file = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDS)
        self._writer.writeheader()
        self._file.flush()
        print(f"[Evidence] Logging to {self.path}")

    def log(
        self,
        speaker_id: str,
        confidence: float,
        lock_state: str,
        motor_command: str,
        cx_norm: Optional[float] = None,
        error_norm: Optional[float] = None,
        faces_detected: int = 0,
        force: bool = False,
    ) -> None:
        if not force and motor_command == self._last_cmd and lock_state != "SEARCHING":
            return
        self._last_cmd = motor_command
        now = time.time()
        row = {
            "timestamp_iso": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
            "unix_ts": f"{now:.3f}",
            "speaker_id": speaker_id,
            "confidence": f"{confidence:.4f}",
            "lock_state": lock_state,
            "motor_command": motor_command,
            "cx_norm": "" if cx_norm is None else f"{cx_norm:.4f}",
            "error_norm": "" if error_norm is None else f"{error_norm:.4f}",
            "faces_detected": str(faces_detected),
        }
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        self._file.close()
