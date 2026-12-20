"""SignaVision: reconocimiento de 5 gestos estáticos en tiempo real.

Uso (desde la raíz del repo, con el .venv activo):
    python app.py
    python app.py --threshold 0.7 --camera 1

Flujo: Camera -> HandDetector -> extract_landmarks -> GesturePredictor
(que normaliza con normalize_landmarks, el contrato ML <-> CV).
Tecla q para salir.
"""

import argparse
import time
from collections import Counter, deque

import cv2

from src.ml.prediction import GesturePredictor
from src.vision.camera import Camera, CameraNotAvailableError, FrameReadError
from src.vision.drawing import draw_landmarks
from src.vision.feature_extraction import extract_landmarks
from src.vision.hand_detection import HandDetector

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

GESTURE_NAMES = {
    "fist": "Puno",
    "palm": "Palma abierta",
    "thumbs_up": "Pulgar arriba",
    "peace": "Paz",
    "ok": "OK",
}

HELP_TEXT = "ESPACIO: iniciar / pausar   |   Q: salir"

WINDOW_NAME = "SignaVision"


def parse_args():
    parser = argparse.ArgumentParser(description="SignaVision en tiempo real")
    parser.add_argument("--camera", type=int, default=0, help="Indice de la webcam")
    parser.add_argument(
        "--threshold", type=float, default=0.8, help="Confianza minima (0-1)"
    )
    parser.add_argument(
        "--smooth", type=int, default=7, help="Fotogramas para suavizar la etiqueta"
    )
    return parser.parse_args()


def smoothed_label(history):
    """Etiqueta mas frecuente en los ultimos fotogramas (evita parpadeos)."""
    valid = [label for label in history if label is not None]
    if not valid:
        return None
    label, count = Counter(valid).most_common(1)[0]
    return label if count > len(history) // 2 else None


def draw_panel(frame, text, color, confidence, fps):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 70), BLACK, -1)
    cv2.putText(frame, text, (10, 45), FONT, 1.2, color, 2)
    if confidence is not None:
        cv2.putText(frame, f"{confidence:.0%}", (10, 65), FONT, 0.5, WHITE, 1)
    cv2.putText(
        frame, f"FPS: {fps:.0f}", (frame.shape[1] - 110, 30), FONT, 0.6, WHITE, 1
    )


def draw_help(frame):
    """Barra inferior con los controles."""
    height, width = frame.shape[:2]
    cv2.rectangle(frame, (0, height - 30), (width, height), BLACK, -1)
    cv2.putText(frame, HELP_TEXT, (10, height - 10), FONT, 0.55, WHITE, 1)


def main():
    args = parse_args()

    # Modelo de gestos: falta el archivo, o está dañado / es de otra versión
    try:
        predictor = GesturePredictor(threshold=args.threshold)
    except FileNotFoundError:
        print("No encuentro models/gesture_model.joblib. Pidele el modelo a Frank.")
        return
    except Exception as error:
        print(
            "No se pudo cargar el modelo de gestos (archivo danado o version "
            f"distinta de scikit-learn): {error}"
        )
        return

    # Modelo de MediaPipe
    try:
        detector = HandDetector()
    except FileNotFoundError:
        print("No encuentro models/hand_landmarker.task. Descargalo de nuevo.")
        return
    except Exception as error:
        print(f"No se pudo iniciar el detector de manos: {error}")
        return

    camera = Camera(args.camera)
    history = deque(maxlen=args.smooth)
    prev_time = time.monotonic()
    detecting = False  # empieza en pausa: ESPACIO para iniciar

    try:
        camera.open()
        while True:
            frame = camera.read()
            confidence = None

            if not detecting:
                text, color = "En pausa", WHITE
            else:
                hand = detector.detect_hand(frame)
                landmarks = extract_landmarks(hand)

                if landmarks is None:
                    history.append(None)
                else:
                    draw_landmarks(frame, hand.landmarks)
                    try:
                        label, confidence = predictor.predict(landmarks)
                    except ValueError:
                        label, confidence = None, None  # datos invalidos: se ignora
                    history.append(label)

                current = smoothed_label(history)
                if landmarks is None:
                    text, color = "Muestra tu mano", WHITE
                elif current is None:
                    text, color = "Gesto no reconocido", YELLOW
                else:
                    text, color = GESTURE_NAMES[current], GREEN

            now = time.monotonic()
            fps = 1 / (now - prev_time) if now > prev_time else 0
            prev_time = now

            draw_panel(frame, text, color, confidence, fps)
            draw_help(frame)
            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                detecting = not detecting
                history.clear()  # que no aparezca el gesto de antes de pausar
            # Cerrar con la X de la ventana
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    except CameraNotAvailableError:
        print("No se pudo abrir la camara. Cierra Zoom/Teams o prueba --camera 1.")
    except FrameReadError:
        print("La camara se desconecto. Revisa la conexion y vuelve a abrir la app.")
    except KeyboardInterrupt:
        pass
    except Exception as error:
        print(f"Error inesperado: {error}")
    finally:
        camera.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
