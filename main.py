# main.py — Execution: real-time posture detection loop
# Pipeline: Camera → Frame → Preprocess → Model → Classify → Display
#
# Press 'q' to quit the application.

import cv2
import time
import config
from data import init_camera, read_frame, preprocess_frame, release_camera
from model import (init_pose_model, detect_landmarks, extract_key_points,
                   classify_posture, draw_pose_landmarks)


def overlay_text(frame, label, details, fps):
    """
    Draw posture label, debug info, and FPS on the frame.

    Parameters
    ----------
    frame   : BGR numpy array
    label   : "Good Posture" / "Bad Posture" / "No Pose Detected"
    details : dict with angle and offset values
    fps     : current frames per second
    """
    # Choose color based on posture label
    if label == "Good Posture":
        color = config.GOOD_POSTURE_COLOR
    elif label == "Bad Posture":
        color = config.BAD_POSTURE_COLOR
    else:
        color = (200, 200, 200)  # Gray for no detection

    # ── Posture label (top-left) ────────────────────────────────────
    cv2.putText(frame, label, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                config.FONT_SCALE, color, config.FONT_THICKNESS,
                cv2.LINE_AA)

    # ── Debug info: angle and offset (below label) ──────────────────
    if details:
        angle_text = f"Angle: {details.get('angle', 'N/A')} deg"
        offset_text = f"Head Offset: {details.get('head_offset', 'N/A')}"
        cv2.putText(frame, angle_text, (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, offset_text, (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)

    # ── FPS counter (top-right) ─────────────────────────────────────
    fps_text = f"FPS: {int(fps)}"
    cv2.putText(frame, fps_text, (frame.shape[1] - 130, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 0), 2, cv2.LINE_AA)

    return frame


def main():
    """Main execution loop for real-time posture detection."""
    # ── Step 1: Initialize camera (Input) ───────────────────────────
    print("[INFO] Initializing camera...")
    cap = init_camera()

    # ── Step 2: Initialize model ────────────────────────────────────
    print("[INFO] Loading MediaPipe Pose Landmarker model...")
    landmarker = init_pose_model()

    print("[INFO] Posture detection started. Press 'q' to quit.")
    prev_time = time.time()
    frame_count = 0

    try:
        while True:
            # ── Step 3: Read frame (Input) ──────────────────────────
            frame = read_frame(cap)
            if frame is None:
                print("[WARN] Empty frame — skipping.")
                continue

            # ── Step 4: Preprocess (BGR → RGB) ──────────────────────
            rgb_frame = preprocess_frame(frame)

            # ── Step 5: Model inference ─────────────────────────────
            # The VIDEO mode requires monotonically increasing timestamps
            timestamp_ms = int(time.time() * 1000)
            result = detect_landmarks(landmarker, rgb_frame, timestamp_ms)

            # ── Step 6: Post-process — extract & classify ───────────
            key_points = extract_key_points(result)
            label, details = classify_posture(key_points)

            # ── Step 7: Output — draw results on frame ──────────────
            frame = draw_pose_landmarks(frame, result)

            # Calculate FPS
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
            prev_time = curr_time

            frame = overlay_text(frame, label, details, fps)

            # ── Display ─────────────────────────────────────────────
            cv2.imshow("Posture Detection", frame)

            # Quit on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("[INFO] Quitting...")
                break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    finally:
        # ── Cleanup ─────────────────────────────────────────────────
        landmarker.close()
        release_camera(cap)
        print("[INFO] Resources released. Goodbye.")


if __name__ == "__main__":
    main()
