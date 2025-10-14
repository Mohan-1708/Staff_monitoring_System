import cv2
import mediapipe as mp
import numpy as np
import requests

# ============================
# Settings
# ============================
video_path = "VID_20251002_182335015.mp4"  # change to your video
DIST_THRESHOLD = 0.25         # shoulder-knee distance threshold for sitting
FRAMES_TO_CONFIRM = 5

# Elbow angle thresholds
STANDING_MIN, STANDING_MAX = 50, 110
SITTING_MIN, SITTING_MAX = 50, 150

# ============================
# MediaPipe setup
# ============================
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False,
                    model_complexity=1,
                    enable_segmentation=False,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# ============================
# Video capture
# ============================
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS) or 30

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

def angle_between(v1, v2):
    v1 = np.array(v1)
    v2 = np.array(v2)
    cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    angle = np.degrees(np.arccos(cos_theta))
    return angle

# ============================
# Run tracking
# ============================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame_count += 1
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Pose landmarks
    pose_results = pose.process(image_rgb)

    # ---------------- Sitting Logic ----------------
    if pose_results.pose_landmarks:
        lm = pose_results.pose_landmarks.landmark
        left_shoulder = np.array([lm[mp_pose.PoseLandmark.LEFT_SHOULDER].x,
                                  lm[mp_pose.PoseLandmark.LEFT_SHOULDER].y])
        left_knee = np.array([lm[mp_pose.PoseLandmark.LEFT_KNEE].x,
                              lm[mp_pose.PoseLandmark.LEFT_KNEE].y])
        shoulder_knee_dist = np.linalg.norm(left_shoulder - left_knee)
        posture = "sitting" if shoulder_knee_dist < DIST_THRESHOLD else "standing"

        # smooth transitions
        if posture != sitting_state:
            sitting_counter += 1
            if sitting_counter >= FRAMES_TO_CONFIRM:
                sitting_state = posture
                sitting_counter = 0
        else:
            sitting_counter = 0

        if sitting_state == "sitting":
            sitting_frames += 1

    # ---------------- Mobile Logic via Elbow Angles ----------------
    mobile_holding = False
    if pose_results.pose_landmarks:
        lm = pose_results.pose_landmarks.landmark

        def get_coords(landmark):
            return np.array([landmark.x, landmark.y])

        l_sh = get_coords(lm[mp_pose.PoseLandmark.LEFT_SHOULDER])
        l_el = get_coords(lm[mp_pose.PoseLandmark.LEFT_ELBOW])
        l_wr = get_coords(lm[mp_pose.PoseLandmark.LEFT_WRIST])
        left_angle = angle_between(l_sh - l_el, l_wr - l_el)

        r_sh = get_coords(lm[mp_pose.PoseLandmark.RIGHT_SHOULDER])
        r_el = get_coords(lm[mp_pose.PoseLandmark.RIGHT_ELBOW])
        r_wr = get_coords(lm[mp_pose.PoseLandmark.RIGHT_WRIST])
        right_angle = angle_between(r_sh - r_el, r_wr - r_el)

        # Choose elbow thresholds based on sitting/standing
        if sitting_state == "sitting":
            ELBOW_MIN, ELBOW_MAX = SITTING_MIN, SITTING_MAX
        else:
            ELBOW_MIN, ELBOW_MAX = STANDING_MIN, STANDING_MAX

        # Debug: print elbow angles
        # print(f"Frame {frame_count}: L={left_angle:.2f}, R={right_angle:.2f}")

        # Count if either elbow is in range
        if (ELBOW_MIN <= left_angle <= ELBOW_MAX) or (ELBOW_MIN <= right_angle <= ELBOW_MAX):
            mobile_counter += 1
            if mobile_counter >= FRAMES_TO_CONFIRM:
                mobile_holding = True
        else:
            mobile_counter = 0

        if mobile_holding:
            mobile_frames += 1

        # Draw landmarks
        mp_drawing.draw_landmarks(frame, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        # Overlay angles (optional)
        cv2.putText(frame, f"L_Elbow: {int(left_angle)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.putText(frame, f"R_Elbow: {int(right_angle)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    # Overlay info
    cv2.putText(frame, f"Sitting: {sitting_state}", (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    cv2.putText(frame, f"Mobile: {'using' if mobile_holding else 'not using'}", (10, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2)
    cv2.putText(frame, f"Sitting Frames: {sitting_frames}", (10, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
    cv2.putText(frame, f"Mobile Frames: {mobile_frames}", (10, 210),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

    display_frame = cv2.resize(frame, (960, 540))
    cv2.imshow("Sitting + Mobile Tracker", display_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
pose.close()
cv2.destroyAllWindows()

# Convert frames to seconds
sitting_time = sitting_frames / fps
mobile_time = mobile_frames / fps

#=================================================================


# Send POST request

data = {
    "staff_id" : 101,
    "sitting_seconds" : 0.23,
    "mobile_seconds" : 47.15
}
response = requests.post("http://localhost:8080/api/", json=data)

# Print response from Spring Boot
print(response.text)

#==================================================================

print(f"✅ Total Sitting Time: {sitting_time:.2f} seconds")
print(f"✅ Total Mobile Usage Time: {mobile_time:.2f} seconds")