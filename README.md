# Automatic Number Plate Recognition (ANPR)

CPU-only, production-style ANPR project implemented with a modular Python pipeline:

**Detection -> Alignment -> OCR -> Validation -> Temporal -> Save**

No deep learning models are used. The system is designed for real webcam input and real captured screenshots.

## Project Overview

This project reads frames from a webcam, finds plate-like regions using classical OpenCV methods, aligns candidates with perspective correction, extracts text with Tesseract OCR, validates with regex, and confirms stable detections over time before saving them to CSV.

## Mandatory Pipeline

1. **Detection (`src/detect.py`)**
   - Grayscale conversion
   - Gaussian blur
   - Canny edge detection
   - Contour filtering by area + aspect ratio + quadrilateral check

2. **Alignment (`src/align.py`)**
   - Perspective transform from detected 4-point contour
   - Normalized plate output (default `450x140`)

3. **OCR (`src/ocr.py`)**
   - Grayscale + bilateral filtering + adaptive threshold
   - `pytesseract` extraction
   - Text cleaning (alphanumeric uppercase only)

4. **Validation (`src/validate.py`)**
   - Regex-based pattern filtering
   - Default pattern: `^[A-Z]{3}[0-9]{3}[A-Z]$`

5. **Temporal Confirmation (`src/temporal.py`)**
   - Rolling buffer of recent valid readings
   - Majority voting
   - Cooldown deduplication per plate

6. **Save**
   - Confirmed plates are appended to `data/plates.csv` with timestamp.

## Project Structure

```text
car-number-plate-extraction/
├── src/
│   ├── camera.py
│   ├── detect.py
│   ├── align.py
│   ├── ocr.py
│   ├── validate.py
│   ├── temporal.py
├── data/
│   └── plates.csv
├── screenshots/
├── requirements.txt
├── README.md
```

## Setup

1. Enter project directory:
   ```bash
   cd car-number-plate-extraction
   ```

2. Create virtual environment (recommended):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Install Tesseract OCR engine on your OS (required by `pytesseract`).

## How to Run Each Module

From the project root:

1. **Camera test**
   ```bash
   python3 src/camera.py
   ```
   - Opens webcam feed and exits on `q`.

2. **Detection on an image**
   ```bash
   python3 src/detect.py --image screenshots/your_capture.png
   ```

3. **Alignment on an image**
   ```bash
   python3 src/align.py --image screenshots/your_capture.png --output screenshots/aligned_plate.png
   ```

4. **OCR on aligned plate image**
   ```bash
   python3 src/ocr.py --image screenshots/aligned_plate.png
   ```

5. **Validation check**
   ```bash
   python3 src/validate.py --text ABC123D
   ```

6. **Full real-time pipeline**
   ```bash
   python3 src/temporal.py
   ```
   - Runs Detection -> Alignment -> OCR -> Validation -> Temporal -> Save on webcam stream.
   - Press `q` to quit.

## Screenshots (Real Tests)

- Capture your own real plate frames from webcam testing.
- Save them in `screenshots/`.
- Suggested naming:
  - `screenshots/test_01_raw.png`
  - `screenshots/test_01_aligned.png`
  - `screenshots/test_02_raw.png`

## Output CSV

Confirmed entries are saved to:

- `data/plates.csv`

Columns:
- `timestamp`
- `plate_text`
- `source`

## Challenges and Future Improvements

### Current challenges
- Plate reflections and motion blur can reduce OCR quality.
- Similar non-plate rectangular regions may pass contour filters.
- Fixed regex assumes one plate format.

### Improvements
- Add region-specific regex profiles.
- Add character-level confidence thresholding.
- Add frame-level quality scoring before OCR.
- Add multi-line plate support.
- Add lightweight plate tracking per bounding box to improve temporal stability.
