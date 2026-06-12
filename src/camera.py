# src/camera.py
"""Quick camera preview — lists devices and shows live feed."""

import argparse
import cv2

from src.camera_util import list_cameras, open_camera


def main():
    parser = argparse.ArgumentParser(description="Test camera feed")
    parser.add_argument("--camera", type=int, default=None, help="Camera index")
    parser.add_argument("--list-cameras", action="store_true", help="List cameras and exit")
    args = parser.parse_args()

    if args.list_cameras:
        list_cameras()
        return

    cap = open_camera(index=args.camera)
    print("Camera test. Press 'q' to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame.")
            break
        cv2.imshow("Camera Test", frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
