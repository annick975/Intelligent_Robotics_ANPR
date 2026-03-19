"""Plate detection using classical OpenCV methods."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
import argparse


@dataclass
class PlateCandidate:
    """Candidate plate location and geometry."""

    contour: np.ndarray
    quad: np.ndarray
    bbox: Tuple[int, int, int, int]
    area: float


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Return points ordered as top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)

    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def detect_plate_regions(
    frame: np.ndarray,
    min_area: int = 1800,
    max_area_ratio: float = 0.2,
    min_aspect_ratio: float = 2.0,
    max_aspect_ratio: float = 6.0,
) -> List[PlateCandidate]:
    """Detect plate-like quadrilateral regions in a frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 70, 180)
    edges = cv2.dilate(edges, np.ones((3, 3), dtype=np.uint8), iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = frame.shape[0] * frame.shape[1]
    max_area = frame_area * max_area_ratio
    candidates: List[PlateCandidate] = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue

        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.03 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        quad = approx.reshape(4, 2).astype(np.float32)
        ordered_quad = _order_points(quad)
        x, y, w, h = cv2.boundingRect(ordered_quad.astype(np.int32))
        if h == 0:
            continue

        aspect_ratio = w / float(h)
        if not (min_aspect_ratio <= aspect_ratio <= max_aspect_ratio):
            continue

        candidates.append(
            PlateCandidate(
                contour=contour,
                quad=ordered_quad,
                bbox=(x, y, w, h),
                area=area,
            )
        )

    candidates.sort(key=lambda item: item.area, reverse=True)
    return candidates


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Detect plate-like regions in one image.")
    parser.add_argument("--image", required=True, help="Path to input image.")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise RuntimeError(f"Could not load image: {args.image}")

    candidates = detect_plate_regions(image)
    vis = image.copy()
    for candidate in candidates[:10]:
        x, y, w, h = candidate.bbox
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)

    cv2.imshow("Detection Result", vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    _cli()
