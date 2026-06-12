"""
Recognize → Track → Command pipeline (tracking stage).

Uses separate align vs hold thresholds so tiny jitter does not
re-trigger MOVED_* after the speaker is centered.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class MotorCommand(str, Enum):
    MOVED_LEFT = "MOVED_LEFT"
    MOVED_RIGHT = "MOVED_RIGHT"
    CENTERED = "CENTERED"
    STOPPED = "STOPPED"
    OUT_OF_FRAME = "OUT_OF_FRAME"
    SCAN = "SCAN"


@dataclass
class TrackResult:
    command: MotorCommand
    cx_norm: Optional[float]
    error_norm: Optional[float]


class TrackingController:
    """
    Maps locked-speaker bbox center to MQTT motor commands.

    Align band (tighter): start tracking toward center.
    Hold band (wider): once STOPPED, ignore small drift until face
    is clearly off-center for several consecutive frames.
    """

    def __init__(
        self,
        deadband_low: float = 0.40,
        deadband_high: float = 0.60,
        hold_move_low: float = 0.33,
        hold_move_high: float = 0.67,
        smooth_alpha: float = 0.22,
        stop_frames: int = 12,
        move_confirm_frames: int = 5,
    ):
        self.deadband_low = deadband_low
        self.deadband_high = deadband_high
        self.hold_move_low = hold_move_low
        self.hold_move_high = hold_move_high
        self.smooth_alpha = smooth_alpha
        self.stop_frames = stop_frames
        self.move_confirm_frames = move_confirm_frames
        self._smooth_x: Optional[float] = None
        self._centered_count = 0
        self._off_center_count = 0
        self._is_holding = False

    @property
    def alignment_phase(self) -> str:
        if self._smooth_x is None:
            return "scan"
        if self._is_holding:
            return "hold"
        if self._smooth_x < self.deadband_low:
            return "align_left"
        if self._smooth_x > self.deadband_high:
            return "align_right"
        if self._centered_count >= self.stop_frames:
            return "hold"
        return "centering"

    @property
    def is_holding(self) -> bool:
        return self._is_holding

    def reset_smooth(self) -> None:
        self._smooth_x = None
        self._centered_count = 0
        self._off_center_count = 0
        self._is_holding = False

    def track_face(self, cx: float, frame_width: int) -> TrackResult:
        raw = cx / max(frame_width, 1)
        if self._smooth_x is None:
            self._smooth_x = raw
        else:
            a = self.smooth_alpha
            self._smooth_x = a * raw + (1.0 - a) * self._smooth_x

        x = self._smooth_x
        error = x - 0.5

        if self._is_holding:
            return self._track_while_holding(x, error)

        if x < self.deadband_low:
            self._centered_count = 0
            self._off_center_count = 0
            return TrackResult(MotorCommand.MOVED_LEFT, x, error)
        if x > self.deadband_high:
            self._centered_count = 0
            self._off_center_count = 0
            return TrackResult(MotorCommand.MOVED_RIGHT, x, error)

        self._centered_count += 1
        self._off_center_count = 0
        if self._centered_count >= self.stop_frames:
            self._is_holding = True
            return TrackResult(MotorCommand.STOPPED, x, error)
        return TrackResult(MotorCommand.CENTERED, x, error)

    def _track_while_holding(self, x: float, error: float) -> TrackResult:
        """Stay STOPPED unless face is clearly off-center for several frames."""
        clearly_left = x < self.hold_move_low
        clearly_right = x > self.hold_move_high

        if clearly_left or clearly_right:
            self._off_center_count += 1
        else:
            self._off_center_count = 0
            return TrackResult(MotorCommand.STOPPED, x, error)

        if self._off_center_count < self.move_confirm_frames:
            return TrackResult(MotorCommand.STOPPED, x, error)

        # Confirmed real drift — resume alignment
        self._is_holding = False
        self._centered_count = 0
        if clearly_left:
            return TrackResult(MotorCommand.MOVED_LEFT, x, error)
        return TrackResult(MotorCommand.MOVED_RIGHT, x, error)

    def out_of_frame(self) -> TrackResult:
        return TrackResult(MotorCommand.OUT_OF_FRAME, None, None)

    def scan(self) -> TrackResult:
        self.reset_smooth()
        return TrackResult(MotorCommand.SCAN, None, None)
