import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from src.vision.camera import Camera
from src.vision.drawing import FONT, GREEN, draw_landmarks

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "hand_landmarker.task"

# Con la imagen espejada, MediaPipe ve la mano contraria
_SWAP_HANDEDNESS = {"Left": "Right", "Right": "Left"}


@dataclass
class HandDetection:
    """Resultado de detectar una mano en un fotograma."""

    landmarks: list  # 21 puntos de MediaPipe con .x, .y, .z
    handedness: str  # "Left" o "Right", la mano real del usuario
    score: float  # confianza del handedness, de 0 a 1


class HandDetector:
    def __init__(
        self,
        model_path=MODEL_PATH,
        num_hands=1,
        min_detection_confidence=0.5,
        min_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        mirrored=True,
    ):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        base_options = python.BaseOptions(model_asset_path=str(model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.mirrored = mirrored  # True si los fotogramas vienen con flip
        self._start = time.monotonic()
        self._last_timestamp_ms = -1

    def detect(self, frame):
        """Recibe un fotograma BGR y devuelve el resultado completo de MediaPipe."""
        if self.detector is None:
            raise RuntimeError("Detector is closed.")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # MediaPipe exige timestamps estrictamente crecientes
        timestamp_ms = int((time.monotonic() - self._start) * 1000)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        return self.detector.detect_for_video(mp_image, timestamp_ms)

    def detect_hand(self, frame):
        """Devuelve un HandDetection con la primera mano, o None si no hay mano."""
        result = self.detect(frame)
        if not result.hand_landmarks:
            return None

        landmarks = result.hand_landmarks[0]
        category = result.handedness[0][0]
        handedness = category.category_name
        if self.mirrored:
            handedness = _SWAP_HANDEDNESS[handedness]

        return HandDetection(landmarks, handedness, category.score)

    def close(self):
        # Seguro de llamar varias veces
        if self.detector is not None:
            self.detector.close()
            self.detector = None


if __name__ == "__main__":
    detector = HandDetector()
    camera = Camera()
    try:
        camera.open()
        prev_time = time.monotonic()
        while True:
            frame = camera.read()
            hand = detector.detect_hand(frame)

            now = time.monotonic()
            fps = 1 / (now - prev_time) if now > prev_time else 0
            prev_time = now

            if hand is None:
                label = "Sin mano"
            else:
                draw_landmarks(frame, hand.landmarks, show_ids=True)
                label = f"Mano: {hand.handedness} ({hand.score:.2f})"

            cv2.putText(frame, label, (10, 30), FONT, 0.8, GREEN, 2)
            cv2.putText(frame, f"FPS: {fps:.0f}", (10, 60), FONT, 0.8, GREEN, 2)
            cv2.imshow("Hand Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        print("Keyboard interrupt received. Exiting...")
    finally:
        camera.release()
        detector.close()
        cv2.destroyAllWindows()
