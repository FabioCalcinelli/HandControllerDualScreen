import cv2
import numpy as np
from typing import Optional, List

from config import BRIGHTNESS_THRESHOLD
from gesture import Gesture

from mediapipe.tasks.python.vision import HandLandmarkerResult
from mediapipe.tasks.python.components.containers import NormalizedLandmark



def find_best_camera() -> cv2.VideoCapture:
    """Priority: External (1, 2) -> Internal (0)."""
    for index in [1, 2, 0]:
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print(f"Connected to camera index: {index}")
                return cap
            cap.release()
    raise FileNotFoundError("Could not find an active camera.")

def is_lid_closed(frame: np.ndarray) -> bool:
    """Checks if the webcam lid is physically closed based on brightness."""
    return bool(np.mean(frame) < BRIGHTNESS_THRESHOLD)

def recognize_gesture(detection_result: HandLandmarkerResult) -> Optional[Gesture]:
    """Maps HandLandmarkerResult to Gesture Enum members."""
    if not detection_result.hand_landmarks:
        return None

    # Each landmark is a NormalizedLandmark object
    landmarks: List[NormalizedLandmark] = detection_result.hand_landmarks[0]

    # Detect finger states (True if Tip Y < Knuckle Y)
    index_up: bool = landmarks[8].y < landmarks[6].y
    middle_up: bool = landmarks[12].y < landmarks[10].y
    ring_up: bool = landmarks[16].y < landmarks[14].y
    pinky_up: bool = landmarks[20].y < landmarks[18].y

    # Thumb check: Horizontal distance (abs delta X)
    thumb_open: bool = abs(landmarks[4].x - landmarks[5].x) > 0.06

    # --- GESTURE HIERARCHY ---

    # 1. INDEX AND MIDDLE UP (Dual Screen)
    if index_up and middle_up and not ring_up and not pinky_up:
        return Gesture.INDEX_MIDDLE_UP

    # 2. "L" SIGN (Abilitate)
    if thumb_open and index_up and not middle_up and not ring_up and not pinky_up:
        return Gesture.L_SIGN

    # 3. "MIDDLE FINGER" (Disabilitate)
    if middle_up and not index_up and not ring_up and not pinky_up:
        return Gesture.FUCK_YOU

    # 4. INDEX UP (Single Screen)
    if index_up and not middle_up and not ring_up and not pinky_up:
        return Gesture.INDEX_UP

    return None