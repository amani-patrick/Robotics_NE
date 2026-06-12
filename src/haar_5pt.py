# src/haar_5pt.py
"""
Haar face detection + practical 5-point landmarks (MediaPipe FaceMesh).
Why this works for you:
- Haar is fast and robust on CPU.
- MediaPipe FaceMesh confirms a real face and gives stable landmarks.
- We extract ONLY 5 keypoints:left_eye, right_eye, nose_tip, mouth_left, mouth_right
- We rebuild bbox from keypoints (centered), so no "aside" offset.
- We reject Haar false positives if FaceMesh doesn't produce landmarks.
Run:
python -m src.haar_5pt
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .mp_landmarks import TasksFaceLandmarker, DEFAULT_MODEL

_MP_IMPORT_ERROR = None
_tasks_landmarker: Optional[TasksFaceLandmarker] = None


def _get_tasks_landmarker(num_faces: int = 5) -> Optional[TasksFaceLandmarker]:
    global _tasks_landmarker, _MP_IMPORT_ERROR
    if _tasks_landmarker is not None:
        return _tasks_landmarker
    if not DEFAULT_MODEL.exists():
        _MP_IMPORT_ERROR = FileNotFoundError(f"Missing {DEFAULT_MODEL}")
        return None
    try:
        _tasks_landmarker = TasksFaceLandmarker(
            model_path=DEFAULT_MODEL,
            num_faces=num_faces,
        )
        return _tasks_landmarker
    except Exception as e:
        _MP_IMPORT_ERROR = e
        return None


# -------------------------
# Data
# -------------------------
@dataclass
class FaceKpsBox:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    kps: np.ndarray
    # (5,2) float32


# -------------------------
# Helpers
# -------------------------
def _estimate_norm_5pt(
    kps_5x2: np.ndarray,
    out_size: Tuple[int, int] = (112, 112),
) -> np.ndarray:
    """
    Build 2x3 affine matrix that maps your 5pts to ArcFace-style template.
    kps order must be: [Leye, Reye, Nose, Lmouth, Rmouth]
    """
    k = kps_5x2.astype(np.float32)

    # ArcFace 112x112 template (InsightFace standard)
    dst = np.array(
        [
            [38.2946, 51.6963],  # left eye
            [73.5318, 51.5014],  # right eye
            [56.0252, 71.7366],  # nose
            [41.5493, 92.3655],  # left mouth
            [70.7299, 92.2041],  # right mouth
        ],
        dtype=np.float32,
    )

    out_w, out_h = int(out_size[0]), int(out_size[1])

    if (out_w, out_h) != (112, 112):
        sx = out_w / 112.0
        sy = out_h / 112.0
        dst = dst * np.array([sx, sy], dtype=np.float32)

    M, _ = cv2.estimateAffinePartial2D(k, dst, method=cv2.LMEDS)
    if M is None:
        M = cv2.getAffineTransform(
            np.array([k[0], k[1], k[2]], dtype=np.float32),
            np.array([dst[0], dst[1], dst[2]], dtype=np.float32),
        )

    return M.astype(np.float32)


def align_face_5pt(
    frame_bgr: np.ndarray,
    kps_5x2: np.ndarray,
    out_size: Tuple[int, int] = (112, 112),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (aligned_bgr, M)
    """
    M = _estimate_norm_5pt(kps_5x2, out_size=out_size)
    out_w, out_h = int(out_size[0]), int(out_size[1])

    aligned = cv2.warpAffine(
        frame_bgr,
        M,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    return aligned, M


def _clip_box_xyxy(b: np.ndarray, W: int, H: int) -> np.ndarray:
    bb = b.astype(np.float32).copy()
    bb[0] = np.clip(bb[0], 0, W - 1)
    bb[1] = np.clip(bb[1], 0, H - 1)
    bb[2] = np.clip(bb[2], 0, W - 1)
    bb[3] = np.clip(bb[3], 0, H - 1)
    return bb


def _bbox_from_5pt(
    kps: np.ndarray,
    pad_x: float = 0.55,
    pad_y_top: float = 0.85,
    pad_y_bot: float = 1.15,
) -> np.ndarray:
    """
    Build a face bbox from 5 keypoints with asymmetric padding.
    """
    k = kps.astype(np.float32)

    x_min = float(np.min(k[:, 0]))
    x_max = float(np.max(k[:, 0]))
    y_min = float(np.min(k[:, 1]))
    y_max = float(np.max(k[:, 1]))

    w = max(1.0, x_max - x_min)
    h = max(1.0, y_max - y_min)

    x1 = x_min - pad_x * w
    x2 = x_max + pad_x * w
    y1 = y_min - pad_y_top * h
    y2 = y_max + pad_y_bot * h

    return np.array([x1, y1, x2, y2], dtype=np.float32)


def _approx_5pt_from_haar_box(x: int, y: int, w: int, h: int) -> np.ndarray:
    """
    Approximate 5 keypoints from a Haar face box when FaceMesh is unavailable.
    """
    x = float(x)
    y = float(y)
    w = float(w)
    h = float(h)
    return np.array(
        [
            [x + 0.32 * w, y + 0.40 * h],  # left eye
            [x + 0.68 * w, y + 0.40 * h],  # right eye
            [x + 0.50 * w, y + 0.58 * h],  # nose tip
            [x + 0.38 * w, y + 0.74 * h],  # left mouth
            [x + 0.62 * w, y + 0.74 * h],  # right mouth
        ],
        dtype=np.float32,
    )


def _ema(prev: Optional[np.ndarray], cur: np.ndarray, alpha: float) -> np.ndarray:
    if prev is None:
        return cur.astype(np.float32)
    return (alpha * prev + (1.0 - alpha) * cur).astype(np.float32)


def _haar_box_ok(w: int, h: int, frame_w: int, frame_h: int) -> bool:
    """Reject Haar false positives (mouth patches, slivers, tiny boxes)."""
    if w < 50 or h < 50:
        return False
    aspect = w / max(h, 1)
    if aspect < 0.65 or aspect > 1.55:
        return False
    if w * h < 0.004 * frame_w * frame_h:
        return False
    return True


def _kps_to_face_box(kps: np.ndarray, frame_w: int, frame_h: int) -> FaceKpsBox:
    box = _bbox_from_5pt(kps, pad_x=0.55, pad_y_top=0.85, pad_y_bot=1.15)
    box = _clip_box_xyxy(box, frame_w, frame_h)
    x1, y1, x2, y2 = box.tolist()
    return FaceKpsBox(
        x1=int(round(x1)),
        y1=int(round(y1)),
        x2=int(round(x2)),
        y2=int(round(y2)),
        score=1.0,
        kps=kps.astype(np.float32),
    )


def _kps_span_ok(kps: np.ndarray, min_eye_dist: float = 12.0) -> bool:
    """Quick sanity filter on 5pt geometry."""
    k = kps.astype(np.float32)
    le, re, no, lm, rm = k

    eye_dist = float(np.linalg.norm(re - le))
    if eye_dist < min_eye_dist:
        return False

    if not (lm[1] > no[1] and rm[1] > no[1]):
        return False

    return True


# -------------------------
# Detector
# -------------------------
class Haar5ptDetector:
    def __init__(
        self,
        haar_xml: Optional[str] = None,
        min_size: Tuple[int, int] = (60, 60),
        smooth_alpha: float = 0.80,
        debug: bool = True,
    ):
        self.debug = bool(debug)
        self.min_size = tuple(map(int, min_size))
        self.smooth_alpha = float(smooth_alpha)

        if haar_xml is None:
            haar_xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

        self.face_cascade = cv2.CascadeClassifier(haar_xml)
        if self.face_cascade.empty():
            raise RuntimeError(f"Failed to load Haar cascade: {haar_xml}")

        self._tasks = _get_tasks_landmarker(num_faces=10)
        if self._tasks is not None:
            if self.debug:
                print("[haar_5pt] Using MediaPipe Tasks face landmarker")
        elif self.debug:
            print(
                "[haar_5pt] MediaPipe Tasks unavailable; "
                "falling back to filtered Haar-only 5pt estimation."
            )
            if _MP_IMPORT_ERROR is not None:
                print(f"[haar_5pt] detail: {_MP_IMPORT_ERROR}")

        self._prev_box: Optional[np.ndarray] = None
        self._prev_kps: Optional[np.ndarray] = None

    def _haar_faces(self, gray: np.ndarray) -> np.ndarray:
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.08,
            minNeighbors=6,
            flags=cv2.CASCADE_SCALE_IMAGE,
            minSize=self.min_size,
        )
        if faces is None or len(faces) == 0:
            return np.zeros((0, 4), dtype=np.int32)
        return faces.astype(np.int32)

    def _detect_tasks(self, frame_bgr: np.ndarray, max_faces: int) -> Tuple[List[FaceKpsBox], Optional[object]]:
        assert self._tasks is not None
        H, W = frame_bgr.shape[:2]
        kps_list, raw = self._tasks.detect_with_raw(frame_bgr, max_faces=max_faces)
        results: List[FaceKpsBox] = []
        for kps in kps_list:
            if not _kps_span_ok(kps, min_eye_dist=12.0):
                continue
            results.append(_kps_to_face_box(kps, W, H))
        return results, raw

    def _detect_haar_fallback(self, frame_bgr: np.ndarray, max_faces: int) -> List[FaceKpsBox]:
        H, W = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        haar_faces = self._haar_faces(gray)
        if haar_faces.shape[0] == 0:
            return []

        areas = haar_faces[:, 2] * haar_faces[:, 3]
        order = np.argsort(areas)[::-1]
        results: List[FaceKpsBox] = []
        for x, y, w, h in haar_faces[order]:
            if not _haar_box_ok(int(w), int(h), W, H):
                continue
            kps = _approx_5pt_from_haar_box(int(x), int(y), int(w), int(h))
            if not _kps_span_ok(kps, min_eye_dist=max(12.0, 0.18 * float(w))):
                continue
            results.append(_kps_to_face_box(kps, W, H))
            if len(results) >= max_faces:
                break
        return results

    def detect(self, frame_bgr: np.ndarray, max_faces: int = 1) -> List[FaceKpsBox]:
        H, W = frame_bgr.shape[:2]

        if self._tasks is not None:
            faces, _ = self._detect_tasks(frame_bgr, max_faces=max_faces)
        else:
            faces = self._detect_haar_fallback(frame_bgr, max_faces=max_faces)

        if not faces:
            return []

        f = faces[0]
        box = np.array([f.x1, f.y1, f.x2, f.y2], dtype=np.float32)
        kps = f.kps
        box_s = _ema(self._prev_box, box, self.smooth_alpha)
        kps_s = _ema(self._prev_kps, kps, self.smooth_alpha)
        self._prev_box = box_s.copy()
        self._prev_kps = kps_s.copy()

        x1, y1, x2, y2 = box_s.tolist()
        return [
            FaceKpsBox(
                x1=int(round(x1)),
                y1=int(round(y1)),
                x2=int(round(x2)),
                y2=int(round(y2)),
                score=1.0,
                kps=kps_s.astype(np.float32),
            )
        ]

    def detect_with_mesh(
        self, frame_bgr: np.ndarray, max_faces: int = 5
    ) -> Tuple[List[FaceKpsBox], Optional[object]]:
        """Multi-face detection for speaker lock. Returns (faces, raw_landmarker_result)."""
        if self._tasks is not None:
            return self._detect_tasks(frame_bgr, max_faces=max_faces)
        return self._detect_haar_fallback(frame_bgr, max_faces=max_faces), None


# -------------------------
# Demo
# -------------------------
def main():
    cap = cv2.VideoCapture(1)

    det = Haar5ptDetector(
        min_size=(70, 70),
        smooth_alpha=0.80,
        debug=True,
    )

    print("Haar + 5pt (FaceMesh) test. Press q to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        faces = det.detect(frame, max_faces=1)
        vis = frame.copy()

        if faces:
            f = faces[0]
            cv2.rectangle(vis, (f.x1, f.y1), (f.x2, f.y2), (0, 255, 0), 2)

            for x, y in f.kps.astype(int):
                cv2.circle(vis, (int(x), int(y)), 3, (0, 255, 0), -1)

            cv2.putText(
                vis,
                "OK",
                (f.x1, max(0, f.y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
        else:
            cv2.putText(
                vis,
                "no face",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
            )

        cv2.imshow("haar_5pt", vis)

        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
