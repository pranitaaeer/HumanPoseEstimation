# Human Pose Estimation & Movement Tracking

A Python-based Human Pose Estimation system that detects and tracks human body landmarks using **MediaPipe Pose Landmarker** and **OpenCV**. The application identifies key body joints, extracts their coordinates, calculates joint angles, and tracks body movements across images and video frames with real-time skeleton visualization.

## Features

- **Human Pose Detection:** Detects human body poses using MediaPipe Pose Landmarker.
- **33 Body Landmarks:** Identifies 33 body landmarks, including shoulders, elbows, wrists, hips, knees, and ankles.
- **Joint Coordinates:** Extracts normalized X, Y, and Z coordinates for body landmarks.
- **Skeleton Visualization:** Draws connected body landmarks and skeleton structures over images and video frames.
- **Joint Angle Calculation:** Calculates 3D joint angles for elbows, shoulders, hips, and knees.
- **Movement Tracking:** Tracks joint displacement between consecutive frames.
- **Angle Change Tracking:** Monitors changes in joint angles across frames.
- **Multiple Input Sources:** Supports webcam, image, and video input.

## Technologies Used

- Python
- OpenCV
- MediaPipe
- NumPy

## Project Structure

```text
HumanPoseEstimation/
│
├── models/
│   └── pose_landmarker_lite.task
│
├── src/
│   ├── __init__.py
│   ├── landmark_extractor.py
│   ├── angle_calculator.py
│   └── movement_tracker.py
│
├── output/
│
├── main.py
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/pranitaaeer/HumanPoseEstimation.git
cd HumanPoseEstimation
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```powershell
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Make sure the MediaPipe Pose Landmarker model file is available at:

```text
models/pose_landmarker_lite.task
```

## Usage

### 1. Run with Webcam

```bash
python main.py
```

Or explicitly specify the webcam:

```bash
python main.py --source 0
```

### 2. Run with an Image

```bash
python main.py --source path/to/image.jpg
```

### 3. Run with a Video

```bash
python main.py --source path/to/video.mp4
```

Press **Q** or **ESC** to close the application.

## How It Works

1. Captures input from a webcam, image, or video.
2. Converts frames from BGR to RGB format.
3. Uses MediaPipe Pose Landmarker to detect human body landmarks.
4. Extracts landmark coordinates and visibility information.
5. Calculates joint angles using detected body landmarks.
6. Tracks joint displacement and angle changes across consecutive frames.
7. Visualizes the human skeleton and movement information on the output frame.

## Output

The application displays:

- Human skeleton with connected body landmarks.
- Important joint coordinates (X, Y, Z).
- Calculated elbow, shoulder, hip, and knee angles.
- Joint movement status (Moving / Stationary).
- Joint displacement and angle changes.

## Applications

- Human movement analysis
- Fitness and exercise monitoring
- Posture analysis
- Sports movement tracking
- Computer vision applications

## Future Improvements

- Exercise repetition counting.
- Posture correction and feedback.
- Movement classification.
- Performance analysis and reporting.
- Support for multiple-person pose tracking.

## Acknowledgements

- [Google MediaPipe](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker)
- [OpenCV](https://opencv.org/)

---

**Developed using Python, OpenCV, and MediaPipe.**