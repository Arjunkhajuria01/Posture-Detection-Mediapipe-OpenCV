# model.py — Model logic: pose estimation and posture classification
# Pipeline stage: Preprocessing → Model → Postprocessing
#
# Model choice: MediaPipe Pose Landmarker (Tasks API)
# ────────────────────────────────────────────────────
# WHY MediaPipe?
#   • Provides 33 high-quality body landmarks out of the box
#   • Runs efficiently on CPU in real-time (optimized for FPS)
#   • No custom training needed — pre-trained and production-ready
#   • Lightweight compared to YOLO or custom deep-learning pose models
#   • Perfect for single-person posture detection from a webcam feed
#
# The new Tasks API (v0.10+) replaces the legacy mp.solutions interface
# with a model-file-based approach using PoseLandmarker.

import math
import cv2
import numpy as np
import mediapipe as mp
import config

# ── MediaPipe Tasks API references ──────────────────────────────────
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
PoseLandmark = mp.tasks.vision.PoseLandmark
PoseLandmarksConnections = mp.tasks.vision.PoseLandmarksConnections
RunningMode = mp.tasks.vision.RunningMode
draw_landmarks = mp.tasks.vision.drawing_utils.draw_landmarks
DrawingSpec = mp.tasks.vision.drawing_utils.DrawingSpec


def init_pose_model():
    """
    Initialize the MediaPipe PoseLandmarker using the Tasks API.

    Returns
    -------
    landmarker : PoseLandmarker
        Configured pose landmarker object for VIDEO mode.
    """
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=config.MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_poses=config.NUM_POSES,
        min_pose_detection_confidence=config.POSE_MIN_DETECTION_CONFIDENCE,
        min_pose_presence_confidence=config.POSE_MIN_PRESENCE_CONFIDENCE,
        min_tracking_confidence=config.POSE_MIN_TRACKING_CONFIDENCE,
    )
    return PoseLandmarker.create_from_options(options)


def detect_landmarks(landmarker, rgb_frame, timestamp_ms):
    """
    Run pose inference on an RGB frame.

    Parameters
    ----------
    landmarker  : PoseLandmarker
    rgb_frame   : numpy.ndarray (RGB)
    timestamp_ms: int — monotonically increasing timestamp in milliseconds

    Returns
    -------
    result : PoseLandmarkerResult
    """
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    return landmarker.detect_for_video(mp_image, timestamp_ms)


def extract_key_points(result):
    """
    Extract key body points needed for posture analysis from the result.

    We use:
      • Nose          (landmark 0 ) — tracks head position
      • Left Ear      (landmark 7 ) — secondary head-forward check
      • Right Ear     (landmark 8 ) — secondary head-forward check
      • Left Shoulder (landmark 11) — shoulder reference
      • Right Shoulder(landmark 12) — shoulder reference
      • Left Hip      (landmark 23) — torso baseline
      • Right Hip     (landmark 24) — torso baseline

    Returns
    -------
    dict with landmark names → (x, y) in normalized coordinates.
    Returns None if no landmarks detected.
    """
    if not result.pose_landmarks or len(result.pose_landmarks) == 0:
        return None

    lm = result.pose_landmarks[0]  # First (and only) detected person

    return {
        "nose":            (lm[PoseLandmark.NOSE].x,
                            lm[PoseLandmark.NOSE].y),
        "left_ear":        (lm[PoseLandmark.LEFT_EAR].x,
                            lm[PoseLandmark.LEFT_EAR].y),
        "right_ear":       (lm[PoseLandmark.RIGHT_EAR].x,
                            lm[PoseLandmark.RIGHT_EAR].y),
        "left_shoulder":   (lm[PoseLandmark.LEFT_SHOULDER].x,
                            lm[PoseLandmark.LEFT_SHOULDER].y),
        "right_shoulder":  (lm[PoseLandmark.RIGHT_SHOULDER].x,
                            lm[PoseLandmark.RIGHT_SHOULDER].y),
        "left_hip":        (lm[PoseLandmark.LEFT_HIP].x,
                            lm[PoseLandmark.LEFT_HIP].y),
        "right_hip":       (lm[PoseLandmark.RIGHT_HIP].x,
                            lm[PoseLandmark.RIGHT_HIP].y),
    }


def _midpoint(p1, p2):
    """Return the midpoint of two (x, y) points."""
    return ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)


def _angle_between_three_points(a, b, c):
    """
    Calculate the angle (in degrees) at point B formed by points A-B-C.

    Uses atan2 approach:
        angle = atan2(cy - by, cx - bx) - atan2(ay - by, ax - bx)

    Returns
    -------
    float : angle in degrees (0–180).
    """
    radians = math.atan2(c[1] - b[1], c[0] - b[0]) - \
              math.atan2(a[1] - b[1], a[0] - b[0])
    angle = abs(math.degrees(radians))
    if angle > 180:
        angle = 360 - angle
    return angle


def classify_posture(key_points):
    """
    Classify posture as 'Good' or 'Bad' using two complementary checks:

    1. **Forward Head Check**
       Compare the vertical offset between the ear midpoint and
       the shoulder midpoint.  When the user leans forward, the ear
       drops closer to (or below) the shoulder line.

    2. **Slouch / Angle Check**
       Compute the angle at the shoulder midpoint formed by:
           nose → shoulder_mid → hip_mid
       An upright posture keeps this angle close to 180°.
       If it drops below the threshold, the user is slouching.

    Parameters
    ----------
    key_points : dict from extract_key_points()

    Returns
    -------
    (label, details) : (str, dict)
        label   — "Good Posture" or "Bad Posture"
        details — intermediate values for debugging / visualization
    """
    if key_points is None:
        return "No Pose Detected", {}

    # Compute midpoints
    shoulder_mid = _midpoint(key_points["left_shoulder"],
                             key_points["right_shoulder"])
    hip_mid = _midpoint(key_points["left_hip"],
                        key_points["right_hip"])
    ear_mid = _midpoint(key_points["left_ear"],
                        key_points["right_ear"])
    nose = key_points["nose"]

    # ── Check 1: Forward head offset ────────────────────────────────
    # In a front-facing webcam the y-axis captures forward lean
    # (head drops lower relative to shoulders when leaning forward).
    head_offset = abs(ear_mid[1] - shoulder_mid[1])

    # ── Check 2: Nose-Shoulder-Hip angle (slouch) ───────────────────
    angle = _angle_between_three_points(nose, shoulder_mid, hip_mid)

    # ── Classification ──────────────────────────────────────────────
    is_slouching = angle < config.SHOULDER_ANGLE_THRESHOLD
    is_head_forward = head_offset < config.NOSE_SHOULDER_OFFSET_THRESHOLD

    details = {
        "angle": round(angle, 1),
        "head_offset": round(head_offset, 4),
        "shoulder_mid": shoulder_mid,
        "hip_mid": hip_mid,
    }

    if is_slouching or is_head_forward:
        return "Bad Posture", details
    return "Good Posture", details


def draw_pose_landmarks(frame, result):
    """
    Draw pose landmarks and connections on the BGR frame.
    Manually draws circles for landmarks and lines for connections.

    Parameters
    ----------
    frame  : numpy.ndarray (BGR)
    result : PoseLandmarkerResult

    Returns
    -------
    frame : annotated BGR frame
    """
    if not result.pose_landmarks or len(result.pose_landmarks) == 0:
        return frame

    h, w, _ = frame.shape
    landmarks = result.pose_landmarks[0]

    # Draw connections
    for connection in PoseLandmarksConnections.POSE_LANDMARKS:
        start_idx = connection.start
        end_idx = connection.end
        start_lm = landmarks[start_idx]
        end_lm = landmarks[end_idx]

        # Convert normalized coordinates to pixel coordinates
        x1, y1 = int(start_lm.x * w), int(start_lm.y * h)
        x2, y2 = int(end_lm.x * w), int(end_lm.y * h)

        cv2.line(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)

    # Draw landmark points
    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

    return frame
