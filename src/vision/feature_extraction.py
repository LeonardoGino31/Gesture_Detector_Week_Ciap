import cv2
import numpy as np

from src.vision.camera import Camera
from src.vision.hand_detection import HandDetector

NUM_LANDMARKS = 21


def extract_landmarks(hand):
    """Extrae las coordenadas de los 21 landmarks de una mano detectada.

    Args:
        hand: un HandDetection (lo que devuelve HandDetector.detect_hand())
            o None si no se detectó mano.

    Returns:
        np.ndarray de forma (21, 3) y tipo float32, con x, y, z normalizados
        de MediaPipe, en el orden de MediaPipe (0 = muñeca ... 20 = punta del
        meñique). None si no hay una detección válida.
    """
    if hand is None:
        return None

    # 4.1: tienen que llegar exactamente 21 puntos
    if len(hand.landmarks) != NUM_LANDMARKS:
        return None

    coords = []
    for landmark in hand.landmarks:
        coords.append([landmark.x, landmark.y, landmark.z])
    array = np.array(coords, dtype=np.float32)

    # 4.2: ningún valor puede ser NaN ni infinito
    if not np.all(np.isfinite(array)):
        return None

    return array   


if __name__ == "__main__":
    detector = HandDetector()
    camera = Camera()
    try:
        camera.open()
        while True:
            frame = camera.read()
            hand = detector.detect_hand(frame)
            landmarks = extract_landmarks(hand)
            if landmarks is not None:
                print(landmarks.shape)
                print(landmarks.dtype)
                print(landmarks[0])
            cv2.imshow("Hand Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        print("Keyboard interrupt received. Exiting...")
    finally:
        camera.release()
        detector.close()
        cv2.destroyAllWindows()
