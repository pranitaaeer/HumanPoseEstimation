
# ==========================================
# HUMAN POSE ESTIMATION
# PHASE 2: LANDMARK EXTRACTION
# ==========================================

import mediapipe as mp

# All 33 MediaPipe Pose landmarks
POSE_LANDMARKS = [
    "NOSE",
    "LEFT_EYE_INNER",
    "LEFT_EYE",
    "LEFT_EYE_OUTER",
    "RIGHT_EYE_INNER",
    "RIGHT_EYE",
    "RIGHT_EYE_OUTER",
    "LEFT_EAR",
    "RIGHT_EAR",
    "MOUTH_LEFT",
    "MOUTH_RIGHT",
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "LEFT_ELBOW",
    "RIGHT_ELBOW",
    "LEFT_WRIST",
    "RIGHT_WRIST",
    "LEFT_PINKY",
    "RIGHT_PINKY",
    "LEFT_INDEX",
    "RIGHT_INDEX",
    "LEFT_THUMB",
    "RIGHT_THUMB",
    "LEFT_HIP",
    "RIGHT_HIP",
    "LEFT_KNEE",
    "RIGHT_KNEE",
    "LEFT_ANKLE",
    "RIGHT_ANKLE",
    "LEFT_HEEL",
    "RIGHT_HEEL",
    "LEFT_FOOT_INDEX",
    "RIGHT_FOOT_INDEX"
]

# Important body joints
KEY_JOINTS = [
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "LEFT_ELBOW",
    "RIGHT_ELBOW",
    "LEFT_WRIST",
    "RIGHT_WRIST",
    "LEFT_HIP",
    "RIGHT_HIP",
    "LEFT_KNEE",
    "RIGHT_KNEE"
]


def extract_landmarks(landmarks, frame_width, frame_height):

    extracted_data = []

    for index, landmark in enumerate(landmarks):

        name = POSE_LANDMARKS[index]

        # Normalized coordinates (0 to 1 approximately)
        x = landmark.x
        y = landmark.y
        z = landmark.z

        # Convert normalized coordinates to pixels
        pixel_x = int(x * frame_width)
        pixel_y = int(y * frame_height)

        visibility = getattr(landmark, "visibility", 0.0)

        landmark_info = {
            "id": index,
            "name": name,
            "x": round(x, 4),
            "y": round(y, 4),
            "z": round(z, 4),
            "pixel_x": pixel_x,
            "pixel_y": pixel_y,
            "visibility": round(visibility, 4)
        }

        extracted_data.append(landmark_info)

    return extracted_data


def get_key_joints(extracted_data):

    keypoints = {}

    for point in extracted_data:

        if point["name"] in KEY_JOINTS:

            keypoints[point["name"]] = point

    return keypoints


def print_landmarks(extracted_data):

    print("\n" + "=" * 75)
    print("             HUMAN BODY LANDMARK COORDINATES")
    print("=" * 75)

    print(
        f"{'ID':<5}{'LANDMARK':<22}"
        f"{'X':<12}{'Y':<12}{'Z':<12}{'VISIBILITY':<12}"
    )

    print("-" * 75)

    for point in extracted_data:

        print(
            f"{point['id']:<5}"
            f"{point['name']:<22}"
            f"{point['x']:<12}"
            f"{point['y']:<12}"
            f"{point['z']:<12}"
            f"{point['visibility']:<12}"
        )

    print("=" * 75)
    print(f"Total landmarks extracted: {len(extracted_data)}")
