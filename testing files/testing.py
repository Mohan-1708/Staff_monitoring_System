import cv2
import mediapipe as mp
import os

# === 1️⃣ Video path ===
video_path = "VID_20251002_182335015.mp4"

print(f"Checking video at: {video_path}")
print("File exists:", os.path.exists(video_path))

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("❌ Cannot open video. Please check path or codec.")
    exit()

print("✅ Video opened successfully.")
print("Video FPS:", cap.get(cv2.CAP_PROP_FPS))
print("Frame count:", cap.get(cv2.CAP_PROP_FRAME_COUNT))

# === 2️⃣ Initialize Mediapipe ===
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=0,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3
)
mp_drawing = mp.solutions.drawing_utils

# === 3️⃣ Process frames ===
frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ No more frames or failed to read frame.")
        break

    frame_count += 1
    results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if results.pose_landmarks:
        print(f"✅ Pose detected at frame {frame_count}")
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        cv2.putText(frame, "Pose Detected ✅", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "No Pose ❌", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Pose Debug", cv2.resize(frame, (960, 540)))
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("✅ Processing finished.")
