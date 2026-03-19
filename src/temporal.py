"""Main ANPR pipeline with temporal confirmation."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Deque, Dict, Optional

import cv2
import pandas as pd

from align import align_plate
from detect import detect_plate_regions
from ocr import read_plate_text
from validate import validate_plate


@dataclass
class TemporalPlateTracker:
    """Confirm plates using majority voting over a rolling buffer."""

    buffer_size: int = 12
    min_confirmations: int = 4
    cooldown_seconds: int = 15
    readings: Deque[str] = field(default_factory=lambda: deque(maxlen=12))
    last_saved_at: Dict[str, datetime] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.readings = deque(maxlen=self.buffer_size)

    def update(self, plate: Optional[str]) -> Optional[str]:
        """Insert one reading and return newly confirmed plate if any."""
        if plate:
            self.readings.append(plate)

        if len(self.readings) < self.min_confirmations:
            return None

        candidate, votes = Counter(self.readings).most_common(1)[0]
        if votes < self.min_confirmations:
            return None

        now = datetime.now()
        last_time = self.last_saved_at.get(candidate)
        if last_time and (now - last_time) < timedelta(seconds=self.cooldown_seconds):
            return None

        self.last_saved_at[candidate] = now
        self.readings.clear()
        return candidate


def save_plate(csv_path: Path, plate: str, source: str = "webcam0") -> None:
    """Append confirmed plate to CSV with timestamp."""
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "plate_text": plate,
        "source": source,
    }

    if csv_path.exists() and csv_path.stat().st_size > 0:
        df = pd.read_csv(csv_path)
        df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
    else:
        df = pd.DataFrame([record])
    df.to_csv(csv_path, index=False)


def main() -> None:
    """Run full ANPR pipeline on webcam stream."""
    project_root = Path(__file__).resolve().parents[1]
    csv_path = project_root / "data" / "plates.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    tracker = TemporalPlateTracker(buffer_size=12, min_confirmations=4, cooldown_seconds=15)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    window_name = "ANPR Pipeline (press q to quit)"
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            display = frame.copy()
            confirmed_plate = None
            candidates = detect_plate_regions(frame)

            for candidate in candidates[:5]:
                x, y, w, h = candidate.bbox
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 255), 2)

                aligned = align_plate(frame, candidate.quad, output_size=(450, 140))
                text = read_plate_text(aligned)
                valid_text = validate_plate(text)
                if valid_text:
                    cv2.putText(
                        display,
                        f"Candidate: {valid_text}",
                        (x, max(20, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )
                    confirmed_plate = tracker.update(valid_text)
                    if confirmed_plate:
                        save_plate(csv_path, confirmed_plate)
                        break

            if confirmed_plate:
                cv2.putText(
                    display,
                    f"CONFIRMED: {confirmed_plate}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 200, 0),
                    3,
                    cv2.LINE_AA,
                )

            cv2.imshow(window_name, display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
