"""
Driver Drowsiness Detection
----------------------------
Uses MediaPipe Face Mesh to locate eye (and mouth) landmarks in real time,
computes the Eye Aspect Ratio (EAR) to tell whether the eyes are open or
closed, and raises a "DROWSINESS ALERT" if the eyes stay closed for too
many consecutive frames. Also flags yawning via Mouth Aspect Ratio (MAR).

Run:
    python main.py                  # webcam (device 0)
    python main.py --source 1       # different webcam index
    python main.py --source path/to/video.mp4   # test on a video file

Press 'q' to quit.
"""

import argparse
import sys
import time

import cv2
import numpy as np
import mediapipe as mp

try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False

# MediaPipe Face Mesh landmark indices for a 6-point eye contour
# (p1, p2, p3, p4, p5, p6) matching the classic Soukupova & Cech EAR scheme.
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

# Mouth landmarks used for a simple yawn ratio.
MOUTH_TOP = 13
MOUTH_BOTTOM = 14
MOUTH_LEFT = 78
MOUTH_RIGHT = 308

EAR_THRESHOLD_DEFAULT = 0.21
EAR_CONSEC_FRAMES_DEFAULT = 20   # ~ frames the eyes must stay closed to alert
MAR_THRESHOLD_DEFAULT = 0.6


def euclidean(a, b):
    return float(np.linalg.norm(np.array(a) - np.array(b)))


def eye_aspect_ratio(landmarks, eye_points, w, h):
    coords = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_points]
    p1, p2, p3, p4, p5, p6 = coords
    vertical1 = euclidean(p2, p6)
    vertical2 = euclidean(p3, p5)
    horizontal = euclidean(p1, p4)
    if horizontal == 0:
        return 0.0
    return (vertical1 + vertical2) / (2.0 * horizontal)


def mouth_aspect_ratio(landmarks, w, h):
    top = (landmarks[MOUTH_TOP].x * w, landmarks[MOUTH_TOP].y * h)
    bottom = (landmarks[MOUTH_BOTTOM].x * w, landmarks[MOUTH_BOTTOM].y * h)
    left = (landmarks[MOUTH_LEFT].x * w, landmarks[MOUTH_LEFT].y * h)
    right = (landmarks[MOUTH_RIGHT].x * w, landmarks[MOUTH_RIGHT].y * h)
    vertical = euclidean(top, bottom)
    horizontal = euclidean(left, right)
    if horizontal == 0:
        return 0.0
    return vertical / horizontal


def beep_alert():
    if HAS_WINSOUND:
        winsound.Beep(1500, 400)


def parse_source(value):
    try:
        return int(value)
    except ValueError:
        return value


def main():
    parser = argparse.ArgumentParser(description="Real-time drowsiness detection")
    parser.add_argument("--source", default="0", help="Webcam index or video file path (default: 0)")
    parser.add_argument("--ear-thresh", type=float, default=EAR_THRESHOLD_DEFAULT, help="EAR below this = eyes closed")
    parser.add_argument("--consec-frames", type=int, default=EAR_CONSEC_FRAMES_DEFAULT, help="Consecutive closed-eye frames before alert")
    parser.add_argument("--mar-thresh", type=float, default=MAR_THRESHOLD_DEFAULT, help="MAR above this = yawning")
    args = parser.parse_args()

    source = parse_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"ERROR: could not open video source: {source}", file=sys.stderr)
        sys.exit(1)

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    closed_frames = 0
    alert_active = False
    prev_time = time.time()

    print("Starting drowsiness detection. Press 'q' to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("End of video / cannot read frame.")
            break

        frame = cv2.flip(frame, 1) if isinstance(source, int) else frame
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        status_text = "No face detected"
        status_color = (0, 165, 255)

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark

            left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
            right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
            ear = (left_ear + right_ear) / 2.0
            mar = mouth_aspect_ratio(landmarks, w, h)

            # Draw eye landmarks
            for idx in LEFT_EYE + RIGHT_EYE:
                pt = (int(landmarks[idx].x * w), int(landmarks[idx].y * h))
                cv2.circle(frame, pt, 2, (0, 255, 0), -1)

            if ear < args.ear_thresh:
                closed_frames += 1
            else:
                closed_frames = 0
                alert_active = False

            if closed_frames >= args.consec_frames:
                alert_active = True

            if alert_active:
                status_text = "DROWSINESS ALERT!"
                status_color = (0, 0, 255)
                cv2.putText(frame, "WAKE UP!", (w // 2 - 120, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                beep_alert()
            elif mar > args.mar_thresh:
                status_text = "Yawn detected"
                status_color = (0, 255, 255)
            else:
                status_text = "Awake"
                status_color = (0, 255, 0)

            cv2.putText(frame, f"EAR: {ear:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"MAR: {mar:.2f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        cv2.putText(frame, f"FPS: {fps:.0f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, status_text, (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)

        cv2.imshow("Drowsiness Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()


if __name__ == "__main__":
    main()
