import cv2
import mediapipe as mp
import time
from typing import Optional, Any
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import HandLandmarkerResult

from config import HOLD_TIME, MODEL_PATH
from gesture import Gesture
from helpers import find_best_camera, recognize_gesture, is_lid_closed

# --- CONFIGURATION ---



class GestureCommander:
    def __init__(self, model_path: str, debug: bool = False):
        # 1. Setup Tasks API
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            running_mode=vision.RunningMode.VIDEO
        )
        self.detector: vision.HandLandmarker = vision.HandLandmarker.create_from_options(options)

        # 2. State & Debugging
        self.is_active: bool = False
        self.gesture_start_time: float = 0.0
        self.last_gesture: Optional[Gesture] = None
        self.debug: bool = debug

        # 3. Display Tracking State
        # We initialize as None so the first command always triggers
        self.current_display_mode: Optional[Gesture] = None

    def draw_debug_info(self, frame: np.ndarray, detection_result: HandLandmarkerResult, gesture: Optional[Gesture]) -> np.ndarray:
        """Draws hand skeleton and status overlay on the frame."""
        if not detection_result.hand_landmarks:
            return frame

        # Draw the landmarks (circles on joints)
        for landmark in detection_result.hand_landmarks[0]:
            x: int = int(landmark.x * frame.shape[1])
            y: int = int(landmark.y * frame.shape[0])
            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

        # Draw status text
        color: tuple[int, int, int] = (0, 255, 0) if self.is_active else (0, 0, 255)
        status_text: str = "SYSTEM: ACTIVE" if self.is_active else "SYSTEM: DISABLED"

        cv2.putText(frame, status_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(frame, f"Gesture: {gesture.name if gesture else 'None'}", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        return frame

    def start(self) -> None:
        cap: cv2.VideoCapture = find_best_camera()
        print(f"Commander active. Debug mode: {self.debug}")

        while cap.isOpened():
            ret: bool
            frame: np.ndarray
            ret, frame = cap.read()
            if not ret: break

            if is_lid_closed(frame):
                if self.debug:
                    try:
                        cv2.destroyWindow("Gesture Debugger")
                    except cv2.error:
                        pass
                time.sleep(2)
                continue

            # Process frame
            timestamp_ms: int = int(time.time() * 1000)
            mp_image: mp.Image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            results: HandLandmarkerResult = self.detector.detect_for_video(mp_image, timestamp_ms)

            # Recognize gesture
            current_gesture: Optional[Gesture] = recognize_gesture(results)
            self.update_state_machine(current_gesture)

            # Debug View
            if self.debug:
                debug_frame: np.ndarray = self.draw_debug_info(frame, results, current_gesture)
                cv2.imshow("Gesture Debugger", debug_frame)

                # Press 'q' to close the debugger window manually
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            time.sleep(0.01)

        cap.release()
        cv2.destroyAllWindows()

    def get_hand_results(self, frame: np.ndarray, timestamp_ms: int) -> HandLandmarkerResult:
        """Converts frame for MediaPipe Tasks and runs detection."""
        mp_image: mp.Image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        return self.detector.detect_for_video(mp_image, timestamp_ms)

    def update_state_machine(self, current_gesture: Optional[Gesture]) -> None:
        """Logic to ensure a gesture is held before firing."""
        if current_gesture == self.last_gesture and current_gesture is not None:
            if time.time() - self.gesture_start_time > HOLD_TIME:
                self.execute_action(current_gesture)
                # 3-second lockout prevents the notification from spamming
                self.gesture_start_time = time.time() + 3.0
        else:
            self.last_gesture = current_gesture
            self.gesture_start_time = time.time()

    def execute_action(self, gesture: Gesture) -> None:
        """
        Handles logic based on Enum members with state-change validation.
        """
        # --- System Toggle Logic ---
        if gesture == Gesture.L_SIGN:
            if not self.is_active:
                self.is_active = True
                print(">>> [SYSTEM ENABLED]: Listening for display commands...")
            return

        if gesture == Gesture.FUCK_YOU:
            if self.is_active:
                self.is_active = False
                print(">>> [SYSTEM DISABLED]: Commands ignored.")
            return

        # --- Functional Logic (Display Switching) ---
        if self.is_active:
            # Dual Screen Logic
            if gesture == Gesture.INDEX_MIDDLE_UP:
                if self.current_display_mode != Gesture.INDEX_MIDDLE_UP:
                    print(">>> [ACTION]: Switching to DUAL SCREEN Mode")
                    # subprocess.run(f"xrandr --output {EXTERNAL_SCR} --auto --right-of {LAPTOP_SCR}", shell=True)
                    self.current_display_mode = Gesture.INDEX_MIDDLE_UP
                else:
                    print("--- [IDLE]: Already in DUAL SCREEN mode. Ignoring.")

            # Single Screen Logic
            elif gesture == Gesture.INDEX_UP:
                if self.current_display_mode != Gesture.INDEX_UP:
                    print(">>> [ACTION]: Switching to SINGLE SCREEN Mode")
                    # subprocess.run(f"xrandr --output {EXTERNAL_SCR} --off", shell=True)
                    self.current_display_mode = Gesture.INDEX_UP
                else:
                    print("--- [IDLE]: Already in SINGLE SCREEN mode. Ignoring.")

if __name__ == "__main__":
    commander = GestureCommander(MODEL_PATH, debug=True)
    commander.start()