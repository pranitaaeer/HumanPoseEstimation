
import cv2
import mediapipe as mp
import argparse
import os
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from src.angle_calculator import calculate_body_angles
from src.movement_tracker import MovementTracker


# =========================================
# CONFIGURATION
# =========================================

MODEL_PATH = "models/pose_landmarker_lite.task"
WINDOW_NAME = "Human Pose Estimation"

# MediaPipe Pose skeleton connections
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12),
    (11, 13), (13, 15),
    (15, 17), (15, 19), (15, 21),
    (17, 19),
    (12, 14), (14, 16),
    (16, 18), (16, 20), (16, 22),
    (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31),
    (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32),
    (28, 32)
]

KEY_JOINTS = {
    "L Shoulder": 11,
    "R Shoulder": 12,
    "L Elbow": 13,
    "R Elbow": 14,
    "L Wrist": 15,
    "R Wrist": 16,
    "L Hip": 23,
    "R Hip": 24,
    "L Knee": 25,
    "R Knee": 26,
}


# =========================================
# DRAW SKELETON
# =========================================

def draw_pose(frame, landmarks):
    height, width = frame.shape[:2]

    for start, end in CONNECTIONS:
        p1 = landmarks[start]
        p2 = landmarks[end]

        visibility1 = getattr(p1, "visibility", 1.0)
        visibility2 = getattr(p2, "visibility", 1.0)

        if visibility1 > 0.5 and visibility2 > 0.5:
            x1, y1 = int(p1.x * width), int(p1.y * height)
            x2, y2 = int(p2.x * width), int(p2.y * height)

            cv2.line(
                frame, (x1, y1), (x2, y2),
                (255, 255, 0), 2
            )

    for landmark in landmarks:
        visibility = getattr(landmark, "visibility", 1.0)

        if visibility > 0.5:
            x = int(landmark.x * width)
            y = int(landmark.y * height)

            cv2.circle(
                frame, (x, y), 5,
                (0, 0, 255), -1
            )


# =========================================
# DISPLAY INFORMATION
# =========================================

def display_information(frame, landmarks, movement_data, angle_data):
    y = 30

    cv2.putText(
        frame, "POSE DETECTED",
        (20, y), cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (0, 255, 0), 2
    )
    y += 35

    cv2.putText(
        frame, "JOINT MOVEMENT",
        (20, y), cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (255, 255, 0), 2
    )
    y += 25

    for joint_name, data in movement_data.items():
        text = (
            f"{joint_name}: {data['status']} "
            f"({data['displacement']} px)"
        )

        cv2.putText(
            frame, text, (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42, (255, 255, 255), 1
        )
        y += 20

    height, width = frame.shape[:2]
    right_x = max(20, width - 340)
    y = 30

    cv2.putText(
        frame, "JOINT ANGLES",
        (right_x, y), cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (0, 255, 255), 2
    )
    y += 28

    for angle_name, data in angle_data.items():
        text = (
            f"{angle_name}: {data['current']} "
            f"(Change: {data['change']:+.2f})"
        )

        cv2.putText(
            frame, text, (right_x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42, (255, 255, 255), 1
        )
        y += 22

    # Display important joint coordinates
    y = height - 190

    cv2.putText(
        frame, "KEY JOINT COORDINATES (X, Y, Z)",
        (20, y), cv2.FONT_HERSHEY_SIMPLEX,
        0.48, (0, 255, 255), 1
    )
    y += 22

    for name, index in KEY_JOINTS.items():
        if index >= len(landmarks):
            continue

        point = landmarks[index]

        text = (
            f"{name}: "
            f"({point.x:.2f}, {point.y:.2f}, {point.z:.2f})"
        )

        cv2.putText(
            frame, text, (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38, (255, 255, 255), 1
        )
        y += 18


# =========================================
# PROCESS ONE FRAME
# =========================================

def process_frame(frame, landmarker, tracker, timestamp_ms=None):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    if timestamp_ms is None:
        results = landmarker.detect(mp_image)
    else:
        results = landmarker.detect_for_video(
            mp_image, timestamp_ms
        )

    if results.pose_landmarks:
        image_landmarks = results.pose_landmarks[0]

        draw_pose(frame, image_landmarks)

        # Calculate joint angles using world landmarks
        if results.pose_world_landmarks:
            world_landmarks = results.pose_world_landmarks[0]
            angles = calculate_body_angles(world_landmarks)
        else:
            angles = {}

        height, width = frame.shape[:2]

        movement_data, angle_data = tracker.update(
            image_landmarks,
            angles,
            width,
            height
        )

        display_information(
            frame,
            image_landmarks,
            movement_data,
            angle_data
        )

    else:
        cv2.putText(
            frame, "NO POSE DETECTED",
            (30, 50), cv2.FONT_HERSHEY_SIMPLEX,
            1, (0, 0, 255), 2
        )

    return frame


# =========================================
# MAIN
# =========================================

def main():
    parser = argparse.ArgumentParser(
        description="Human Pose Estimation System"
    )

    parser.add_argument(
        "--source",
        default="0",
        help="0 for webcam, or provide image/video file path"
    )

    args = parser.parse_args()

    if not os.path.exists(MODEL_PATH):
        print("ERROR: Pose model file not found:", MODEL_PATH)
        return

    source = args.source

    is_webcam = source.isdigit()
    is_image = (
        not is_webcam and
        source.lower().endswith(
            (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        )
    )

    if is_webcam or not is_image:
        running_mode = vision.RunningMode.VIDEO
    else:
        running_mode = vision.RunningMode.IMAGE

    base_options = python.BaseOptions(
        model_asset_path=MODEL_PATH
    )

    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=running_mode,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    tracker = MovementTracker()

    with vision.PoseLandmarker.create_from_options(options) as landmarker:

        # IMAGE INPUT
        if is_image:
            frame = cv2.imread(source)

            if frame is None:
                print("ERROR: Could not open image:", source)
                return

            frame = process_frame(
                frame, landmarker, tracker
            )

            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.imshow(WINDOW_NAME, frame)

            print("Image processed. Press Q or ESC to exit.")
            while True:
                key = cv2.waitKey(0) & 0xFF
                if key in (ord("q"), 27):
                    break

        # WEBCAM OR VIDEO INPUT
        else:
            camera_source = int(source) if is_webcam else source

            cap = cv2.VideoCapture(camera_source)

            if not cap.isOpened():
                print("ERROR: Could not open camera/video:", source)
                return

            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

            start_time = time.perf_counter()
            frame_number = 0

            while True:
                success, frame = cap.read()

                if not success:
                    print("Video ended or frame could not be read.")
                    break

                # VIDEO timestamps must increase monotonically
                timestamp_ms = int(
                    (time.perf_counter() - start_time) * 1000
                )

                # Ensure timestamp increases even for fast frames
                timestamp_ms = max(
                    timestamp_ms, frame_number
                )
                frame_number += 1

                frame = process_frame(
                    frame,
                    landmarker,
                    tracker,
                    timestamp_ms
                )

                cv2.imshow(WINDOW_NAME, frame)

                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), 27):
                    break

            cap.release()

    cv2.destroyAllWindows()
    print("Pose estimation session completed.")


if __name__ == "__main__":
    main()
