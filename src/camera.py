"""Webcam utility for live feed testing."""

from __future__ import annotations

import cv2


def run_camera(camera_index: int = 0) -> None:
    """Open webcam, display frames, and exit on 'q'."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}.")

    window_name = "ANPR Camera Feed (press q to quit)"
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    """CLI entry point."""
    run_camera(camera_index=0)


if __name__ == "__main__":
    main()
