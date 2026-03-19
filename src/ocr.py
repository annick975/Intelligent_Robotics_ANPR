"""OCR utilities for aligned plate images."""

from __future__ import annotations

import argparse
import re

import cv2
import numpy as np
import pytesseract


def preprocess_for_ocr(plate_img: np.ndarray) -> np.ndarray:
    """Convert plate image into high-contrast OCR-ready image."""
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)
    binary = cv2.adaptiveThreshold(
        filtered,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        35,
        11,
    )
    return binary


def clean_ocr_text(raw_text: str) -> str:
    """Keep only uppercase alphanumeric characters."""
    cleaned = re.sub(r"[^A-Za-z0-9]", "", raw_text or "")
    return cleaned.upper()


def read_plate_text(plate_img: np.ndarray) -> str:
    """Extract text from a normalized plate image."""
    ocr_input = preprocess_for_ocr(plate_img)
    config = "--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    raw_text = pytesseract.image_to_string(ocr_input, config=config)
    return clean_ocr_text(raw_text)


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Run OCR on a plate image.")
    parser.add_argument("--image", required=True, help="Path to aligned plate image.")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise RuntimeError(f"Could not load image: {args.image}")

    text = read_plate_text(image)
    print(text)


if __name__ == "__main__":
    _cli()
