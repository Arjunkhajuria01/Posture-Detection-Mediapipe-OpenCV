# config.py — Central configuration for posture detection system
# All tunable parameters are stored here to avoid hardcoding thresholds.

import os

# ── MediaPipe Pose Model Path ────────────────────────────────────────
# The new MediaPipe Tasks API requires a .task model file.
MODEL_PATH = os.path.join(os.path.dirname(__file__), "pose_landmarker_full.task")

# ── MediaPipe Pose Settings ──────────────────────────────────────────
POSE_MIN_DETECTION_CONFIDENCE = 0.5     # Minimum confidence to accept a detection
POSE_MIN_PRESENCE_CONFIDENCE = 0.5      # Minimum confidence for pose presence
POSE_MIN_TRACKING_CONFIDENCE = 0.5      # Minimum confidence to maintain tracking
NUM_POSES = 1                           # Detect a single person

# ── Camera Settings ──────────────────────────────────────────────────
CAMERA_INDEX = 0                        # Default webcam
FRAME_WIDTH = 640                       # Capture width
FRAME_HEIGHT = 480                      # Capture height

# ── Posture Detection Thresholds ─────────────────────────────────────
# Forward head posture: if the ear midpoint is too close vertically to
# the shoulder midpoint, the user is leaning forward.
# Measured in normalized coordinates (0.0 – 1.0).
NOSE_SHOULDER_OFFSET_THRESHOLD = 0.06

# Slouch detection: angle formed at the shoulder between nose and hip.
# A healthy upright posture keeps this angle close to 180° (vertical).
# If the angle drops below this threshold, the user is slouching.
SHOULDER_ANGLE_THRESHOLD = 155          # degrees

# ── Display Settings ─────────────────────────────────────────────────
GOOD_POSTURE_COLOR = (0, 200, 0)        # Green (BGR)
BAD_POSTURE_COLOR = (0, 0, 230)         # Red   (BGR)
FONT_SCALE = 1.0
FONT_THICKNESS = 2
