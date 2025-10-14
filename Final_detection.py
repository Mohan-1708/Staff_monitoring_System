import cv2
import mediapipe as mp
import numpy as np
import json
import time
import requests

# ============================
# Settings
# ============================
video_path = "VID_20251002_182335015.mp4"
staff_id = 1
DIST_THRESHOLD = 0.25
PHONE_DIST_THRESHOLD = 0.15
FRAMES_TO_CONFIRM = 5
SKIP_RATE = 50

# ============================
# Setup Mediapipe
# ============================
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils

# ============================
# Video capture
# ============================
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("❌ Cannot open video")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS) or 30
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"✅ Video opened | FPS: {fps} | Frames: {total_frames}")

# ============================
# State trackers
# ============================
sitting_state = "standing"
mobile_state = "not using"
sitting_counter = 0
mobile_counter = 0
sitting_frames = 0
mobile_frames = 0
processed_frames = 0

frame_count = 0
start_time = time.time()

# ============================
# Helper functions
# ============================
def get_coords(lm, name):
    return np.array([lm[name].x, lm[name].y])

def distance(p1, p2):
    return np.linalg.norm(p1 - p2)

# ============================
# Frame loop
# ============================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # ✅ Skip frames
    if frame_count % SKIP_RATE != 0:
        continue

    processed_frames += 1

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    if results.pose_landmarks:
        lm = results.pose_landmarks.landmark

        # ---- Sitting detection ----
        shoulder = get_coords(lm, mp_pose.PoseLandmark.LEFT_SHOULDER)
        knee = get_coords(lm, mp_pose.PoseLandmark.LEFT_KNEE)
        shoulder_knee_dist = distance(shoulder, knee)
        posture = "sitting" if shoulder_knee_dist < DIST_THRESHOLD else "standing"

        if posture != sitting_state:
            sitting_counter += 1
            if sitting_counter >= FRAMES_TO_CONFIRM:
                sitting_state = posture
                sitting_counter = 0
        else:
            sitting_counter = 0

        if sitting_state == "sitting":
            sitting_frames += 1

        # ---- Mobile detection ----
        nose = get_coords(lm, mp_pose.PoseLandmark.NOSE)
        left_wrist = get_coords(lm, mp_pose.PoseLandmark.LEFT_WRIST)
        right_wrist = get_coords(lm, mp_pose.PoseLandmark.RIGHT_WRIST)

        left_dist = distance(left_wrist, nose)
        right_dist = distance(right_wrist, nose)

        if left_dist < PHONE_DIST_THRESHOLD or right_dist < PHONE_DIST_THRESHOLD:
            mobile_counter += 1
            if mobile_counter >= FRAMES_TO_CONFIRM:
                mobile_state = "using"
        else:
            mobile_counter = 0
            mobile_state = "not using"

        if mobile_state == "using":
            mobile_frames += 1

cap.release()
pose.close()

# ============================
# Compute times
# ============================
end_time = time.time()
processing_time_s = end_time - start_time

sitting_seconds = (sitting_frames / fps) * SKIP_RATE
mobile_seconds = (mobile_frames / fps) * SKIP_RATE
total_duration_seconds = (total_frames / fps)

# teaching = total - sitting - mobile
teaching_seconds = max(total_duration_seconds - (sitting_seconds + mobile_seconds), 0)


summary = {
    "staffId": 1,
    "sittingSeconds": round(sitting_seconds),
    "mobileSeconds":round(mobile_seconds),
    "teachingSeconds": round(teaching_seconds),
    "entryTime": "2025-10-14T10:00:00",
    "exitTime": "2025-10-14T10:03:00",
    "date": "2025-10-14",
    "time": "2025-10-14T10:08:00",
    "totalDurationInClass": round(total_duration_seconds)
}



output_file = f"activity_summary_{staff_id}.json"
with open(output_file, "w") as f:
    json.dump(summary, f, indent=4)

print(f"\n✅ JSON summary saved: {output_file}")
print(json.dumps(summary, indent=4))



print(summary)

# ============================
# Optional: send to backend
# ============================
try:
    url = "http://localhost:8080/api/"
    response = requests.post(url, json=summary)
    print("Server response:", response.text)
except Exception as e:
    print("⚠️ Could not send to server:", e)
