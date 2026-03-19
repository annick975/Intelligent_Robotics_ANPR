"""Validation logic for OCR plate strings."""

from __future__ import annotations

import argparse
import re
from typing import Optional

PLATE_REGEX = re.compile(r"^[A-Z]{3}[0-9]{3}[A-Z]$")


def validate_plate(text: str) -> Optional[str]:
    """Return normalized text if plate matches expected pattern."""
    normalized = (text or "").strip().upper()
    if PLATE_REGEX.fullmatch(normalized):
        return normalized
    return None


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Validate OCR text as a plate.")
    parser.add_argument("--text", required=True, help="OCR output text to validate.")
    args = parser.parse_args()

    result = validate_plate(args.text)
    if result:
        print(f"VALID: {result}")
    else:
        print("INVALID")


if __name__ == "__main__":
    _cli()
