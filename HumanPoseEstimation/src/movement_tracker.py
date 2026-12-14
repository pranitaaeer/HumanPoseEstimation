
import math


class MovementTracker:
    def __init__(self, movement_threshold=5.0):
        self.previous_positions = {}
        self.previous_angles = {}
        self.movement_threshold = movement_threshold

        self.joint_indices = {
            "Left Shoulder": 11,
            "Right Shoulder": 12,
            "Left Elbow": 13,
            "Right Elbow": 14,
            "Left Wrist": 15,
            "Right Wrist": 16,
            "Left Hip": 23,
            "Right Hip": 24,
            "Left Knee": 25,
            "Right Knee": 26,
        }

    def update(self, landmarks, angles, frame_width, frame_height):
        movement_data = {}

        for joint_name, index in self.joint_indices.items():
            if index >= len(landmarks):
                continue

            landmark = landmarks[index]
            visibility = getattr(landmark, "visibility", 1.0)

            if visibility < 0.5:
                continue

            current_x = landmark.x * frame_width
            current_y = landmark.y * frame_height

            if joint_name in self.previous_positions:
                old_x, old_y = self.previous_positions[joint_name]

                displacement = math.sqrt(
                    (current_x - old_x) ** 2 +
                    (current_y - old_y) ** 2
                )

                status = (
                    "Moving"
                    if displacement >= self.movement_threshold
                    else "Stationary"
                )
            else:
                displacement = 0.0
                status = "Initializing"

            movement_data[joint_name] = {
                "displacement": round(displacement, 2),
                "status": status
            }

            self.previous_positions[joint_name] = (
                current_x, current_y
            )

        angle_changes = {}

        for angle_name, current_angle in angles.items():
            if current_angle is None:
                continue

            if angle_name in self.previous_angles:
                change = current_angle - self.previous_angles[angle_name]
            else:
                change = 0.0

            angle_changes[angle_name] = {
                "current": round(current_angle, 2),
                "change": round(change, 2)
            }

            self.previous_angles[angle_name] = current_angle

        return movement_data, angle_changes
