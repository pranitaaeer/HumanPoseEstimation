
import numpy as np


# ==========================================
# JOINT ANGLE CALCULATOR
# ==========================================

def calculate_angle(point_a, point_b, point_c):
    """
    Calculates angle ABC using three 2D/3D points.
    Point B is the joint.
    """

    a = np.array(point_a, dtype=float)
    b = np.array(point_b, dtype=float)
    c = np.array(point_c, dtype=float)

    vector_ba = a - b
    vector_bc = c - b

    norm_ba = np.linalg.norm(vector_ba)
    norm_bc = np.linalg.norm(vector_bc)

    if norm_ba == 0 or norm_bc == 0:
        return None

    cosine_angle = np.dot(vector_ba, vector_bc) / (
        norm_ba * norm_bc
    )

    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)

    angle = np.degrees(np.arccos(cosine_angle))

    return round(float(angle), 2)


# ==========================================
# GET 3D LANDMARK COORDINATES
# ==========================================

def get_point(landmarks, index):

    landmark = landmarks[index]

    return [
        landmark.x,
        landmark.y,
        landmark.z
    ]


# ==========================================
# CALCULATE BODY JOINT ANGLES
# ==========================================

def calculate_body_angles(landmarks):

    angles = {}

    # --------------------------------------
    # LEFT ELBOW
    # Shoulder - Elbow - Wrist
    # --------------------------------------

    angles["left_elbow"] = calculate_angle(
        get_point(landmarks, 11),
        get_point(landmarks, 13),
        get_point(landmarks, 15)
    )

    # --------------------------------------
    # RIGHT ELBOW
    # --------------------------------------

    angles["right_elbow"] = calculate_angle(
        get_point(landmarks, 12),
        get_point(landmarks, 14),
        get_point(landmarks, 16)
    )

    # --------------------------------------
    # LEFT SHOULDER
    # Elbow - Shoulder - Hip
    # --------------------------------------

    angles["left_shoulder"] = calculate_angle(
        get_point(landmarks, 13),
        get_point(landmarks, 11),
        get_point(landmarks, 23)
    )

    # --------------------------------------
    # RIGHT SHOULDER
    # --------------------------------------

    angles["right_shoulder"] = calculate_angle(
        get_point(landmarks, 14),
        get_point(landmarks, 12),
        get_point(landmarks, 24)
    )

    # --------------------------------------
    # LEFT HIP
    # Shoulder - Hip - Knee
    # --------------------------------------

    angles["left_hip"] = calculate_angle(
        get_point(landmarks, 11),
        get_point(landmarks, 23),
        get_point(landmarks, 25)
    )

    # --------------------------------------
    # RIGHT HIP
    # --------------------------------------

    angles["right_hip"] = calculate_angle(
        get_point(landmarks, 12),
        get_point(landmarks, 24),
        get_point(landmarks, 26)
    )

    # --------------------------------------
    # LEFT KNEE
    # Hip - Knee - Ankle
    # --------------------------------------

    angles["left_knee"] = calculate_angle(
        get_point(landmarks, 23),
        get_point(landmarks, 25),
        get_point(landmarks, 27)
    )

    # --------------------------------------
    # RIGHT KNEE
    # --------------------------------------

    angles["right_knee"] = calculate_angle(
        get_point(landmarks, 24),
        get_point(landmarks, 26),
        get_point(landmarks, 28)
    )

    return angles
