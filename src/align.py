"""Plate alignment and normalization utilities."""

from __future__ import annotations

import argparse
from typing import Tuple

import cv2
import numpy as np

from detect import detect_plate_regions


def align_plate(
    frame: np.ndarray,
    quad: np.ndarray,
    output_size: Tuple[int, int] = (450, 140),
) -> np.ndarray:
    """Perspective-normalize a detected plate quadrilateral."""
    dst_w, dst_h = output_size
    destination = np.array(
        [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
        dtype=np.float32,
    )

    transform = cv2.getPerspectiveTransform(quad.astype(np.float32), destination)
    aligned = cv2.warpPerspective(frame, transform, (dst_w, dst_h))
    return aligned


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Align top detected plate from one image.")
    parser.add_argument("--image", required=True, help="Path to input image.")
    parser.add_argument("--output", default="aligned_plate.png", help="Output file path.")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise RuntimeError(f"Could not load image: {args.image}")

    candidates = detect_plate_regions(image)
    if not candidates:
        raise RuntimeError("No plate-like region detected.")

    aligned = align_plate(image, candidates[0].quad)
    cv2.imwrite(args.output, aligned)
    cv2.imshow("Aligned Plate", aligned)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    _cli()
