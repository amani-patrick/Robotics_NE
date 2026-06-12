"""
MediaPipe Tasks API face landmarker (Python 3.13 compatible).

Replaces the removed mediapipe.solutions.face_mesh API.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Same indices as legacy FaceMesh (478-point topology)
IDX_LEFT_EYE = 33
IDX_RIGHT_EYE = 263
IDX_NOSE_TIP = 1
IDX_MOUTH_LEFT = 61
IDX_MOUTH_RIGHT = 291

DEFAULT_MODEL = Path("models/face_landmarker.task")


class TasksFaceLandmarker:
    """Thin wrapper around mediapipe.tasks FaceLandmarker."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL,
        num_faces: int = 5,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Face landmarker model not found: {model_path}\n"
                "Download with:\n"
                "  curl -L -o models/face_landmarker.task "
                "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                "face_landmarker/float16/1/face_landmarker.task"
            )

        base = python.BaseOptions(model_asset_path=str(model_path))
        opts = vision.FaceLandmarkerOptions(
            base_options=base,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=num_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._detector = vision.FaceLandmarker.create_from_options(opts)
        self._num_faces = num_faces

    @staticmethod
    def _landmarks_to_kps5(landmarks, width: int, height: int) -> np.ndarray:
        idxs = [
            IDX_LEFT_EYE,
            IDX_RIGHT_EYE,
            IDX_NOSE_TIP,
            IDX_MOUTH_LEFT,
            IDX_MOUTH_RIGHT,
        ]
        pts = [[landmarks[j].x * width, landmarks[j].y * height] for j in idxs]
        kps = np.array(pts, dtype=np.float32)
        if kps[0, 0] > kps[1, 0]:
            kps[[0, 1]] = kps[[1, 0]]
        if kps[3, 0] > kps[4, 0]:
            kps[[3, 4]] = kps[[4, 3]]
        return kps

    def detect(
        self, frame_bgr: np.ndarray, max_faces: Optional[int] = None
    ) -> List[np.ndarray]:
        """
        Returns list of (5,2) keypoint arrays in pixel coordinates, one per face.
        """
        limit = max_faces if max_faces is not None else self._num_faces
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._detector.detect(mp_image)

        if not result.face_landmarks:
            return []

        kps_list: List[np.ndarray] = []
        for face_lm in result.face_landmarks[:limit]:
            kps_list.append(self._landmarks_to_kps5(face_lm, w, h))
        return kps_list

    def detect_with_raw(
        self, frame_bgr: np.ndarray, max_faces: Optional[int] = None
    ) -> Tuple[List[np.ndarray], object]:
        """Returns (kps_list, raw FaceLandmarkerResult)."""
        limit = max_faces if max_faces is not None else self._num_faces
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._detector.detect(mp_image)

        if not result.face_landmarks:
            return [], result

        kps_list = [
            self._landmarks_to_kps5(face_lm, w, h)
            for face_lm in result.face_landmarks[:limit]
        ]
        return kps_list, result
