# Real-Time Posture Detection

A minimal real-time posture detection system using **Python**, **OpenCV**, and **MediaPipe Pose**.

## Pipeline

```
Camera → Frame Capture → BGR→RGB Preprocessing → MediaPipe Pose Landmarker → Landmark Extraction → Posture Classification → Display
```

## How It Works

The system uses two complementary checks to classify posture:

1. **Forward Head Detection** — Compares the vertical offset between the ear midpoint and the shoulder midpoint. If the head drops too close to the shoulders (leaning forward), posture is flagged as bad.

2. **Slouch Angle Detection** — Computes the angle at the shoulder midpoint formed by `nose → shoulder → hip`. An upright posture keeps this angle near 180°. If it falls below the configured threshold (default: 155°), slouching is detected.

## Model Choice

**MediaPipe Pose Landmarker** was chosen because:
- 33 high-quality body landmarks with no custom training required
- Optimized for real-time CPU inference
- Lightweight compared to YOLO or custom deep-learning pose models
- Ideal for single-person webcam-based detection

## Project Structure

```
├── config.py                    # All tunable parameters (thresholds, camera, model)
├── data.py                      # Preprocessing: camera capture, frame handling
├── model.py                     # Model logic: pose detection, posture classification
├── main.py                      # Execution: real-time detection loop
├── pose_landmarker_full.task    # MediaPipe model weights (downloaded separately)
├── requirements.txt             # Python dependencies
├── AGENT.md                     # AI agent guidelines
└── README.md                    # This file
```

## Setup

```bash
# 1. Install dependencies
pip3 install -r requirements.txt

# 2. Download the pose model (if not already present)
curl -L -o pose_landmarker_full.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task

# 3. Run the application
python3 main.py
```

Press **q** to quit the application.

## Configuration

All thresholds are in `config.py` — adjust without touching logic:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `SHOULDER_ANGLE_THRESHOLD` | 155° | Angle below which slouching is detected |
| `NOSE_SHOULDER_OFFSET_THRESHOLD` | 0.06 | Min ear-shoulder offset for good posture |
| `NUM_POSES` | 1 | Number of people to detect |

## Requirements

- Python 3.8+
- Webcam
- macOS / Windows / Linux
