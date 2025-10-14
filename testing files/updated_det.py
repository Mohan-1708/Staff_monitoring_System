# import cv2
# import mediapipe as mp
# import numpy as np
# import requests
#
# # ============================
# # Settings
# # ============================
# video_path = "VID_20251002_182335015.mp4"  # change to your video path
# DIST_THRESHOLD = 0.25         # shoulder-knee distance threshold for sitting
# FRAMES_TO_CONFIRM = 5
#
# # Elbow angle thresholds
# STANDING_MIN, STANDING_MAX = 50, 110
# SITTING_MIN, SITTING_MAX = 50, 150
#
# # ============================
# # MediaPipe setup
# # ============================
# mp_pose = mp.solutions.pose
# pose = mp_pose.Pose(static_image_mode=False,
#                     model_complexity=1,
#                     enable_segmentation=False,
#                     min_detection_confidence=0.5,
#                     min_tracking_confidence=0.5)
# mp_drawing = mp.solutions.drawing_utils
#
# # ============================
# # Video capture
# # ============================
# cap = cv2.VideoCapture(video_path)
# fps = cap.get(cv2.CAP_PROP_FPS) or 30
#
# # ============================
# # State trackers
# # ============================
# sitting_state = "standing"
# sitting_counter = 0
# sitting_frames = 0
#
# mobile_counter = 0
# mobile_frames = 0
#
# frame_count = 0
#
#
# def angle_between(v1, v2):
#     """Compute angle between two vectors"""
#     v1 = np.array(v1)
#     v2 = np.array(v2)
#     cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
#     cos_theta = np.clip(cos_theta, -1.0, 1.0)
#     return np.degrees(np.arccos(cos_theta))
#
#
# # ============================
# # Run tracking
# # ============================
# while cap.isOpened():
#     ret, frame = cap.read()
#     if not ret:
#         break
#     frame_count += 1
#     image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#
#     # Pose landmarks
#     pose_results = pose.process(image_rgb)
#
#     # ---------------- Sitting Logic ----------------
#     if pose_results.pose_landmarks:
#         lm = pose_results.pose_landmarks.landmark
#         left_shoulder = np.array([lm[mp_pose.PoseLandmark.LEFT_SHOULDER].x,
#                                   lm[mp_pose.PoseLandmark.LEFT_SHOULDER].y])
#         left_knee = np.array([lm[mp_pose.PoseLandmark.LEFT_KNEE].x,
#                               lm[mp_pose.PoseLandmark.LEFT_KNEE].y])
#         shoulder_knee_dist = np.linalg.norm(left_shoulder - left_knee)
#         posture = "sitting" if shoulder_knee_dist < DIST_THRESHOLD else "standing"
#
#         # Smooth transitions
#         if posture != sitting_state:
#             sitting_counter += 1
#             if sitting_counter >= FRAMES_TO_CONFIRM:
#                 sitting_state = posture
#                 sitting_counter = 0
#         else:
#             sitting_counter = 0
#
#         if sitting_state == "sitting":
#             sitting_frames += 1
#
#     # ---------------- Mobile Logic (Enhanced) ----------------
#     mobile_holding = False
#     if pose_results.pose_landmarks:
#         lm = pose_results.pose_landmarks.landmark
#
#         def get_coords(landmark):
#             return np.array([landmark.x, landmark.y])
#
#         # Key points
#         nose = get_coords(lm[mp_pose.PoseLandmark.NOSE])
#         l_sh = get_coords(lm[mp_pose.PoseLandmark.LEFT_SHOULDER])
#         l_el = get_coords(lm[mp_pose.PoseLandmark.LEFT_ELBOW])
#         l_wr = get_coords(lm[mp_pose.PoseLandmark.LEFT_WRIST])
#         r_sh = get_coords(lm[mp_pose.PoseLandmark.RIGHT_SHOULDER])
#         r_el = get_coords(lm[mp_pose.PoseLandmark.RIGHT_ELBOW])
#         r_wr = get_coords(lm[mp_pose.PoseLandmark.RIGHT_WRIST])
#
#         # Elbow angles
#         left_angle = angle_between(l_sh - l_el, l_wr - l_el)
#         right_angle = angle_between(r_sh - r_el, r_wr - r_el)
#
#         # Face distances
#         left_face_dist = np.linalg.norm(l_wr - nose)
#         right_face_dist = np.linalg.norm(r_wr - nose)
#
#         # Both-hands distance symmetry
#         hands_close = np.linalg.norm(l_wr - r_wr) < 0.2  # small distance → likely holding notes
#
#         # Choose elbow thresholds based on posture
#         if sitting_state == "sitting":
#             ELBOW_MIN, ELBOW_MAX = SITTING_MIN, SITTING_MAX
#         else:
#             ELBOW_MIN, ELBOW_MAX = STANDING_MIN, STANDING_MAX
#
#         # Mobile detection with improved conditions
#         # Must satisfy: (angle range + close to face + not both hands together)
#         if (((ELBOW_MIN <= left_angle <= ELBOW_MAX) and left_face_dist < 0.2) or
#             ((ELBOW_MIN <= right_angle <= ELBOW_MAX) and right_face_dist < 0.2)) and not hands_close:
#             mobile_counter += 1
#             if mobile_counter >= FRAMES_TO_CONFIRM:
#                 mobile_holding = True
#         else:
#             mobile_counter = 0
#
#         if mobile_holding:
#             mobile_frames += 1
#
#         # Draw landmarks
#         mp_drawing.draw_landmarks(frame, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
#
#         # Overlay angles (debug)
#         cv2.putText(frame, f"L_Elbow: {int(left_angle)}", (10, 30),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
#         cv2.putText(frame, f"R_Elbow: {int(right_angle)}", (10, 60),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
#
#     # ---------------- Overlay Info ----------------
#     cv2.putText(frame, f"Sitting: {sitting_state}", (10, 100),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
#     cv2.putText(frame, f"Mobile: {'using' if mobile_holding else 'not using'}", (10, 140),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2)
#     cv2.putText(frame, f"Sitting Frames: {sitting_frames}", (10, 180),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
#     cv2.putText(frame, f"Mobile Frames: {mobile_frames}", (10, 210),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
#
#     display_frame = cv2.resize(frame, (960, 540))
#     cv2.imshow("Staff Monitoring System", display_frame)
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break
#
# # ============================
# # Cleanup
# # ============================
# cap.release()
# pose.close()
# cv2.destroyAllWindows()
#
# # Convert frames to seconds
# sitting_time = sitting_frames / fps
# mobile_time = mobile_frames / fps
#
# # ============================
# # Send to Spring Boot API
# # ============================
# # url = "http://localhost:8080/api/video/data"
# #
# # data = {
# #     "staff_id": 101,
# #     "sitting_seconds": round(sitting_time, 2),
# #     "mobile_seconds": round(mobile_time, 2)
# # }
# #
# # try:
# #     response = requests.post(url, json=data)
# #     print("✅ Data sent successfully!")
# #     print("Response:", response.text)
# # except Exception as e:
# #     print("❌ Error sending data:", e)
#
# # ============================
# # Final Output
# # ============================
# print(f"\n✅ Total Sitting Time: {sitting_time:.2f} seconds")
# print(f"✅ Total Mobile Usage Time: {mobile_time:.2f} seconds")

#=========================================================================================================
import cv2
import mediapipe as mp
import numpy as np
import time


# ============================
# Settings
# ============================
print("Hello")
video_path = r"D:\Python projects - all\Mini_project\VID_20251002_182335015.mp4"
DIST_THRESHOLD = 0.25         # shoulder–knee distance threshold for sitting
FRAMES_TO_CONFIRM = 5
ANGLE_DIFF_THRESHOLD = 25     # if both elbows differ less than this → likely book, not phone

# Elbow angle thresholds
STANDING_MIN, STANDING_MAX = 50, 110
SITTING_MIN, SITTING_MAX = 50, 150

# ============================
# Mediapipe setup
# ============================
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False,
                    model_complexity=1,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5)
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
def angle_between(v1, v2):
    v1, v2 = np.array(v1), np.array(v2)
    cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))

def get_coords(lm, name):
    return np.array([lm[name].x, lm[name].y])

# ============================
# Run tracking
# ============================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("⚠️ No more frames")
        break

    frame_count += 1
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    if results.pose_landmarks:
        lm = results.pose_landmarks.landmark
        # ------------- Sitting detection -------------
        shoulder = get_coords(lm, mp_pose.PoseLandmark.LEFT_SHOULDER)
        knee = get_coords(lm, mp_pose.PoseLandmark.LEFT_KNEE)
        shoulder_knee_dist = np.linalg.norm(shoulder - knee)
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

        # ------------- Elbow angle detection -------------
        l_sh = get_coords(lm, mp_pose.PoseLandmark.LEFT_SHOULDER)
        l_el = get_coords(lm, mp_pose.PoseLandmark.LEFT_ELBOW)
        l_wr = get_coords(lm, mp_pose.PoseLandmark.LEFT_WRIST)
        left_angle = angle_between(l_sh - l_el, l_wr - l_el)

        r_sh = get_coords(lm, mp_pose.PoseLandmark.RIGHT_SHOULDER)
        r_el = get_coords(lm, mp_pose.PoseLandmark.RIGHT_ELBOW)
        r_wr = get_coords(lm, mp_pose.PoseLandmark.RIGHT_WRIST)
        right_angle = angle_between(r_sh - r_el, r_wr - r_el)

        # Choose elbow thresholds
        if sitting_state == "sitting":
            ELBOW_MIN, ELBOW_MAX = SITTING_MIN, SITTING_MAX
        else:
            ELBOW_MIN, ELBOW_MAX = STANDING_MIN, STANDING_MAX

        # Detect likely "book" usage — both elbows similar & within wide range
        angle_diff = abs(left_angle - right_angle)
        likely_book = angle_diff < ANGLE_DIFF_THRESHOLD

        # If only one elbow bent → possible phone use
        possible_mobile = ((ELBOW_MIN <= left_angle <= ELBOW_MAX) ^
                           (ELBOW_MIN <= right_angle <= ELBOW_MAX))

        mobile_holding = False
        if possible_mobile and not likely_book:
            mobile_counter += 1
            if mobile_counter >= FRAMES_TO_CONFIRM:
                mobile_holding = True
        else:
            mobile_counter = 0

        if mobile_holding:
            mobile_frames += 1

        # Draw landmarks
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        # Overlay text
        cv2.putText(frame, f"L_Elbow: {int(left_angle)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.putText(frame, f"R_Elbow: {int(right_angle)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        cv2.putText(frame, f"Sitting: {sitting_state}", (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.putText(frame, f"Mobile: {'using' if mobile_holding else 'not using'}", (10, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2)
        cv2.putText(frame, f"SittingFrames: {sitting_frames}", (10, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        cv2.putText(frame, f"MobileFrames: {mobile_frames}", (10, 210),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

    display = cv2.resize(frame, (960, 540))
    cv2.imshow("Staff Monitoring - Level 1", display)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
pose.close()
cv2.destroyAllWindows()

# ============================
# Calculate durations
# ============================
sitting_time = sitting_frames / fps
mobile_time = mobile_frames / fps
print(f"\n✅ Sitting time: {sitting_time:.2f} sec")
print(f"✅ Mobile time: {mobile_time:.2f} sec")

# ============================
# Send data to backend
# ============================
try:
    url = "http://localhost:8080/api/video/data"
    data = {
        "staff_id": 101,
        "sitting_seconds": round(sitting_time, 2),
        "mobile_seconds": round(mobile_time, 2)
    }
    response = requests.post(url, json=data)
    print("Server response:", response.text)
except Exception as e:
    print("⚠️ Could not send to server:", e)
