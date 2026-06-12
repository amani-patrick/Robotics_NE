"""OpenCV preview helpers — resizable windows and resolution-aware overlays."""

from __future__ import annotations

import os
from typing import Iterable, List, Sequence, Tuple

# Qt imshow toolbar needs system fonts; silence QFontDatabase spam on Linux
for _font_dir in (
    "/usr/share/fonts/truetype/dejavu",
    "/usr/share/fonts/TTF",
    "/usr/share/fonts/truetype/liberation",
):
    if os.path.isdir(_font_dir):
        os.environ.setdefault("QT_QPA_FONTDIR", _font_dir)
        break

import cv2
import numpy as np

DEFAULT_MIN_DISPLAY_WIDTH = 960


def setup_display_window(title: str, width: int = 1280, height: int = 720) -> None:
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, width, height)


def prepare_display(frame: np.ndarray, min_width: int = DEFAULT_MIN_DISPLAY_WIDTH) -> np.ndarray:
    """Upscale tiny camera frames so preview windows stay readable."""
    h, w = frame.shape[:2]
    if w >= min_width:
        return frame
    scale = min_width / w
    return cv2.resize(
        frame,
        (int(w * scale), int(h * scale)),
        interpolation=cv2.INTER_LINEAR,
    )


def font_metrics(h: int, w: int) -> Tuple[float, int, int, int, int]:
    return _font_metrics(h, w)


def _font_metrics(h: int, w: int) -> Tuple[float, int, int, int, int]:
    ref = 480.0
    s = min(h, w) / ref
    font_scale = max(0.35, min(0.75, 0.62 * s))
    thickness = max(1, int(round(2 * s)))
    outline = max(1, thickness + 1)
    line_step = max(14, int(round(26 * s)))
    margin = max(8, int(round(16 * s)))
    return font_scale, thickness, outline, line_step, margin


def draw_text_lines(
    frame: np.ndarray,
    lines: Sequence[str],
    *,
    x: int | None = None,
    y_start: int | None = None,
    fg: Tuple[int, int, int] = (255, 255, 255),
    bg: Tuple[int, int, int] = (0, 0, 0),
) -> None:
    h, w = frame.shape[:2]
    font_scale, thickness, outline, line_step, margin = _font_metrics(h, w)
    x = margin if x is None else x
    y = (margin + line_step) if y_start is None else y_start

    for line in lines:
        if not line:
            continue
        cv2.putText(
            frame,
            line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            bg,
            outline,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            fg,
            thickness,
            cv2.LINE_AA,
        )
        y += line_step


def draw_hud(
    frame: np.ndarray,
    lines: Sequence[str],
    *,
    fg: Tuple[int, int, int] = (0, 255, 255),
    bg: Tuple[int, int, int] = (0, 0, 0),
) -> None:
    """Single status block on a semi-transparent bar (no overlap with face labels)."""
    if not lines:
        return
    h, w = frame.shape[:2]
    _, _, _, line_step, margin = _font_metrics(h, w)
    bar_h = min(h, margin * 2 + line_step * len(lines))
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), bg, -1)
    cv2.addWeighted(overlay, 0.60, frame, 0.40, 0, frame)
    draw_text_lines(frame, lines, fg=fg, bg=bg)


def compact_overlay(h: int, w: int) -> bool:
    return h < 240 or w < 320
