"""
Camera discovery and selection.

Uses Linux sysfs to find real V4L2 devices, avoids duplicate metadata nodes,
and prefers USB-attached cameras over built-in sensors.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2

# Quiet OpenCV while probing non-capture / duplicate nodes
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
try:
    cv2.setLogLevel(cv2.LOG_LEVEL_ERROR)
except AttributeError:
    pass


@dataclass
class CameraInfo:
    index: int
    name: str
    width: int
    height: int
    backend: str
    bus_path: str
    is_usb: bool
    score: int


def _sysfs_video_nodes() -> List[int]:
    nodes: List[int] = []
    base = Path("/sys/class/video4linux")
    if not base.exists():
        return nodes
    for entry in sorted(base.glob("video*")):
        if not entry.name.startswith("video"):
            continue
        try:
            nodes.append(int(entry.name.replace("video", "")))
        except ValueError:
            continue
    return nodes


def _device_name(index: int) -> str:
    path = Path(f"/sys/class/video4linux/video{index}/name")
    if path.exists():
        return path.read_text(encoding="utf-8", errors="replace").strip()
    return f"Camera {index}"


def _bus_path(index: int) -> str:
    """Physical device id — used to dedupe video0/video1 from the same camera."""
    try:
        resolved = Path(f"/sys/class/video4linux/video{index}").resolve()
        parts = resolved.parts
        if "video4linux" in parts:
            i = parts.index("video4linux")
            return str(Path(*parts[:i]))
    except OSError:
        pass
    return f"unknown-{index}"


def _is_usb_device(index: int) -> bool:
    bus = _bus_path(index).lower()
    return "/usb" in bus


def _sysfs_node_index(index: int) -> int:
    path = Path(f"/sys/class/video4linux/video{index}/index")
    if path.exists():
        try:
            return int(path.read_text().strip())
        except ValueError:
            pass
    return index


def _usb_port_hint(index: int) -> str:
    bus = _bus_path(index)
    if "/usb" not in bus.lower():
        return "built-in"
    # e.g. .../usb3/3-4/3-4.3/3-4.3:1.0 -> 3-4.3
    parts = bus.replace("\\", "/").split("/")
    for p in reversed(parts):
        if p.startswith("3-") and ":" not in p:
            return f"USB {p}"
    return "USB"


def _likely_project_camera(name: str) -> bool:
    lower = name.lower()
    return any(k in lower for k in ("wed", "web", "falcon", "uvc", "hd camera"))


def _score_camera(name: str, width: int, height: int, is_usb: bool) -> int:
    score = 0
    lower = name.lower()
    if is_usb:
        score += 120
    elif any(k in lower for k in ("integrated", "built-in", "internal", "laptop")):
        score -= 80
    if _likely_project_camera(name):
        score += 60
    if any(k in lower for k in ("falcon", "uvc", "hd", "webcam")):
        score += 40
    score += min(width * height // 10_000, 80)
    return score


def _try_open(index: int) -> Optional[CameraInfo]:
    """Open with V4L2 only; return info if the node delivers frames."""
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        return None

    ok, _ = cap.read()
    if not ok:
        cap.release()
        return None

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    backend = cap.getBackendName()
    cap.release()

    name = _device_name(index)
    bus = _bus_path(index)
    usb = _is_usb_device(index)
    return CameraInfo(
        index=index,
        name=name,
        width=w,
        height=h,
        backend=backend,
        bus_path=bus,
        is_usb=usb,
        score=_score_camera(name, w, h, usb),
    )


def probe_cameras(max_index: Optional[int] = None) -> List[CameraInfo]:
    """
    Return one entry per physical camera (deduped), capture-capable only.
    """
    indices = _sysfs_video_nodes()
    if max_index is not None:
        indices = [i for i in indices if i < max_index]

    # Prefer sysfs capture nodes (index 0) — skip metadata siblings like video1
    capture_indices = [i for i in indices if _sysfs_node_index(i) == 0]
    try_indices = capture_indices if capture_indices else indices

    raw: List[CameraInfo] = []
    for idx in try_indices:
        info = _try_open(idx)
        if info is not None:
            raw.append(info)

    # One node per physical device — prefer capture node (sysfs index 0), then higher score
    by_bus: dict[str, CameraInfo] = {}
    for cam in raw:
        key = cam.bus_path
        existing = by_bus.get(key)
        if existing is None:
            by_bus[key] = cam
            continue
        cand_rank = (
            1 if _sysfs_node_index(cam.index) == 0 else 0,
            cam.score,
            cam.width * cam.height,
        )
        exist_rank = (
            1 if _sysfs_node_index(existing.index) == 0 else 0,
            existing.score,
            existing.width * existing.height,
        )
        if cand_rank > exist_rank:
            by_bus[key] = cam

    return sorted(by_bus.values(), key=lambda c: c.index)


def list_cameras(max_index: Optional[int] = None) -> None:
    cams = probe_cameras(max_index)
    if not cams:
        print("No capture-capable cameras found.")
        print("Tips:")
        print("  - Plug in the USB camera (FalconEye) and run again")
        print("  - Check: ls /dev/video*")
        print("  - Check you are in the 'video' group: groups")
        return

    print("Available cameras:")
    for c in cams:
        src = "USB" if c.is_usb else "built-in"
        port = _usb_port_hint(c.index)
        tag = " ← likely FalconEye/servo cam" if _likely_project_camera(c.name) else ""
        print(
            f"  [{c.index}] {c.name}  {c.width}x{c.height}  "
            f"({src} {port}, score={c.score}){tag}"
        )
    if len(cams) > 1:
        print("\nPreview each to confirm which is mounted on the servo:")
        for c in cams:
            print(f"  python -m src.camera --camera {c.index}")
    best = pick_camera(cams)
    note = ""
    if best.is_usb and "integrated" in best.name.lower():
        note = "  (may be laptop USB webcam — preview before enrolling)"
    print(f"\nAuto-select would use index {best.index} ({best.name}){note}")


def pick_camera(cams: List[CameraInfo]) -> CameraInfo:
    if not cams:
        raise RuntimeError("No working camera found.")
    return max(cams, key=lambda c: (c.score, c.width * c.height, -c.index))


def open_camera(
    index: Optional[int] = None,
    max_probe: Optional[int] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> cv2.VideoCapture:
    cams = probe_cameras(max_probe)
    if not cams:
        raise RuntimeError(
            "No capture-capable camera found. "
            "Run: python -m src.camera --list-cameras"
        )

    if index is not None:
        match = next((c for c in cams if c.index == index), None)
        if match is None:
            available = ", ".join(f"{c.index} ({c.name})" for c in cams)
            raise RuntimeError(
                f"Camera index {index} not available. Working cameras: {available}"
            )
        chosen = match
    else:
        chosen = pick_camera(cams)

    cap = cv2.VideoCapture(chosen.index, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera index {chosen.index}")

    # Use probed native resolution by default — forcing HD on weak USB cams causes glitches
    if width is None and height is None:
        if chosen.width > 0 and chosen.height > 0:
            width = min(chosen.width, 640)
            height = min(chosen.height, 480)
            if chosen.width > width:
                height = int(chosen.height * width / chosen.width)
        else:
            width, height = 640, 480
    if width and height:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src = "USB" if chosen.is_usb else "built-in"
    print(
        f"[Camera] Using index {chosen.index}: {chosen.name} "
        f"({actual_w}x{actual_h}, {src})"
    )
    return cap
