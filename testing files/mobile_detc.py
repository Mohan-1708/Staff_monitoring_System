import cv2
import mediapipe as mp
import numpy as np
import requests

# ============================
# Settings
# ============================
video_path = "VID_20251002_182335015.mp4"
DIST_THRESHOLD = 0.25        # shoulder–knee distance threshold for sitting
FRAMES_TO_CONFIRM = 5
PHONE_DIST_THRESHOLD = 0.15  # wrist–face distance threshold
SKIP_RATE = 50               # ✅ process every 50th frame only

# ============================
# Mediapipe setup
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
print(f"✅ Video opened | FPS: {fps}")

# ============================
# State trackers
# ============================
sitting_state = "standing"
sitting_counter = 0
sitting_frames = 0

mobile_state = "not using"
mobile_counter = 0
mobile_frames = 0

frame_count = 0

# ============================
# Helper functions
# ============================
def get_coords(lm, name):
    return np.array([lm[name].x, lm[name].y])

def distance(p1, p2):
    return np.linalg.norm(p1 - p2)

# ============================
# Run tracking
# ============================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("⚠️ No more frames or cannot read frame")
        break

    frame_count += 1

    # ✅ Skip frames to speed up processing
    if frame_count % SKIP_RATE != 0:
        continue

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    if results.pose_landmarks:
        lm = results.pose_landmarks.landmark

        # ----- Sitting detection -----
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

        # ----- Mobile (talking on phone) detection -----
        nose = get_coords(lm, mp_pose.PoseLandmark.NOSE)
        left_wrist = get_coords(lm, mp_pose.PoseLandmark.LEFT_WRIST)
        right_wrist = get_coords(lm, mp_pose.PoseLandmark.RIGHT_WRIST)

        left_dist = distance(left_wrist, nose)
        right_dist = distance(right_wrist, nose)

        # Check if any wrist is near the face
        mobile_holding = (left_dist < PHONE_DIST_THRESHOLD or right_dist < PHONE_DIST_THRESHOLD)

        if mobile_holding:
            mobile_counter += 1
            if mobile_counter >= FRAMES_TO_CONFIRM:
                mobile_state = "using"
        else:
            mobile_counter = 0
            mobile_state = "not using"

        if mobile_state == "using":
            mobile_frames += 1

        # Draw pose landmarks
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        # Overlay info
        cv2.putText(frame, f"Frame: {frame_count}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.putText(frame, f"Sitting: {sitting_state}", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.putText(frame, f"Mobile: {mobile_state}", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2)
        cv2.putText(frame, f"L_Dist: {left_dist:.2f}  R_Dist: {right_dist:.2f}", (10, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    # ✅ Optional: comment this out to disable live preview
    cv2.imshow("Staff Monitoring (Skip 50)", cv2.resize(frame, (960, 540)))
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
pose.close()
cv2.destroyAllWindows()

# ============================
# Calculate durations
# ============================
# Multiply by SKIP_RATE to convert processed frames → actual time
sitting_time = (sitting_frames / fps) * SKIP_RATE
mobile_time = (mobile_frames / fps) * SKIP_RATE

print(f"\n✅ Total sitting time: {sitting_time:.2f} sec")
print(f"✅ Total mobile (talking) time: {mobile_time:.2f} sec")

# ============================
# Send data to backend
# ============================
try:
    url = "http://localhost:8080/api/video/data"
    data = {
        "staff_id": 1,
        "sitting_seconds": round(sitting_time, 2),
        "mobile_seconds": round(mobile_time, 2)
    }

    response = requests.post(url, json=data)
    print("Server response:", response.text)
except Exception as e:
    print("⚠️ Could not send to server:", e)
