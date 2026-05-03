# data.py — Preprocessing: camera capture and frame preparation
# Pipeline stage: Input → Preprocessing
# Handles webcam initialization, frame reading, and cleanup.

import cv2
import config


def init_camera(index=config.CAMERA_INDEX,
                width=config.FRAME_WIDTH,
                height=config.FRAME_HEIGHT):
    """
    Initialize the webcam capture.

    Returns
    -------
    cap : cv2.VideoCapture
        Opened video capture object.

    Raises
    ------
    RuntimeError
        If the camera cannot be opened.
    """
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera at index {index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def read_frame(cap):
    """
    Read a single frame from the capture device.

    Returns
    -------
    frame : numpy.ndarray or None
        BGR frame if successful, None otherwise.
    """
    ret, frame = cap.read()
    if not ret or frame is None:
        return None
    return frame


def preprocess_frame(frame):
    """
    Convert BGR frame to RGB for MediaPipe processing.
    MediaPipe expects RGB input.

    Returns
    -------
    rgb_frame : numpy.ndarray
        RGB version of the input frame.
    """
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def release_camera(cap):
    """Release camera resources."""
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()
