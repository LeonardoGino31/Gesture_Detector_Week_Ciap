"""SignaVision: reconocimiento de 5 gestos estáticos en tiempo real.

Uso (desde la raíz del repo, con el .venv activo):
    python app.py
    python app.py --threshold 0.7 --camera 1
    python app.py --profile          # mide el tiempo de cada etapa (CV-11)
    python app.py --width 640 --height 480   # fija la resolución de la cámara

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
    parser.add_argument(
        "--reject-scale",
        type=float,
        default=1.25,
        help="Margen del rechazo por distancia; mas alto acepta mas, 0 lo apaga",
    )
    parser.add_argument(
        "--width", type=int, default=None, help="Ancho de la camara (opcional)"
    )
    parser.add_argument(
        "--height", type=int, default=None, help="Alto de la camara (opcional)"
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Imprime cuanto tarda cada etapa (camara, MediaPipe, modelo, dibujo)",
    )
    return parser.parse_args()


class StageTimer:
    """Mide el tiempo medio de cada etapa del bucle (para CV-11).

    Solo cuenta los fotogramas con la detección activa: los de pausa se descartan.
    """

    def __init__(self, enabled, report_every=150):
        self.enabled = enabled
        self.report_every = report_every
        self.totals = {}
        self.frames = 0
        self._frame = {}
        self._start = None

    def start(self):
        if self.enabled:
            self._frame = {}
            self._start = time.perf_counter()

    def mark(self, stage):
        if not self.enabled:
            return
        now = time.perf_counter()
        self._frame[stage] = self._frame.get(stage, 0.0) + (now - self._start)
        self._start = now

    def end_frame(self):
        if not self.enabled:
            return
        for stage, seconds in self._frame.items():
            self.totals[stage] = self.totals.get(stage, 0.0) + seconds
        self.frames += 1
        if self.frames % self.report_every == 0:
            self.report()

    def report(self):
        if not self.enabled or not self.frames:
            return
        parts = [
            f"{k}: {v / self.frames * 1000:.1f} ms" for k, v in self.totals.items()
        ]
        total = sum(self.totals.values()) / self.frames * 1000
        fps = 1000 / total if total else 0
        print(
            f"[{self.frames} frames] " + " | ".join(parts) + f" | total: {total:.1f} ms"
        )
        print(f"    FPS maximo por procesamiento: {fps:.0f}")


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
        predictor = GesturePredictor(
            threshold=args.threshold, reject_scale=args.reject_scale or None
        )
    except FileNotFoundError:
        print(
            "No encuentro models/gesture_model.joblib. "
            "Entrénalo con: python -m src.ml.training"
        )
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

    camera = Camera(args.camera, width=args.width, height=args.height)
    history = deque(maxlen=args.smooth)
    prev_time = time.monotonic()
    detecting = False  # empieza en pausa: ESPACIO para iniciar
    timer = StageTimer(args.profile)

    try:
        camera.open()
        if args.profile:
            width = int(camera.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(camera.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"Resolucion de la camara: {width}x{height}")
        while True:
            timer.start()
            frame = camera.read()
            timer.mark("camara")
            confidence = None

            if not detecting:
                text, color = "En pausa", WHITE
            else:
                hand = detector.detect_hand(frame)
                landmarks = extract_landmarks(hand)
                timer.mark("mediapipe")

                if landmarks is None:
                    history.append(None)
                else:
                    draw_landmarks(frame, hand.landmarks)
                    try:
                        label, confidence = predictor.predict(landmarks)
                    except ValueError:
                        label, confidence = None, None  # datos invalidos: se ignora
                    history.append(label)
                timer.mark("modelo")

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
            timer.mark("dibujo")
            if detecting:
                timer.end_frame()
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
        timer.report()
        camera.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
