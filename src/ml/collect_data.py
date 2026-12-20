"""Recolección del dataset de gestos (ML-03).

Uso (desde la raíz del repo, con el .venv activo):
    python -m src.ml.collect_data --person frank

Controles:
    1-5   elegir gesto (fist, palm, thumbs_up, peace, ok)
    r     empezar / pausar la grabación del gesto elegido
    q     salir

Usa Camera, HandDetector y extract_landmarks de Gino tal cual: Camera ya aplica
el flip y HandDetector ya corrige el handedness, así que aquí NO se voltea nada.
"""

import argparse
import csv
from pathlib import Path

import cv2

from src.ml.preprocessing import GESTURES, RAW_COLUMNS
from src.vision.camera import Camera
from src.vision.feature_extraction import extract_landmarks
from src.vision.hand_detection import HandDetector

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "data" / "raw" / "gestos.csv"
HEADER = ["label", "person", "handedness", *RAW_COLUMNS]

# Conexiones entre landmarks para dibujar la mano (mp.solutions ya no existe)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]  # fmt: skip

GREEN = (0, 255, 0)
RED = (0, 0, 255)
WHITE = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def parse_args():
    parser = argparse.ArgumentParser(description="Recolectar muestras de gestos")
    parser.add_argument("--person", required=True, help="Id de quien graba")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--every",
        type=int,
        default=3,
        help="Guardar 1 de cada N fotogramas mientras graba (evita duplicados)",
    )
    parser.add_argument(
        "--target", type=int, default=250, help="Muestras objetivo por gesto"
    )
    return parser.parse_args()


def load_counts(path):
    """Cuenta las muestras que ya hay por gesto para esta sesión."""
    counts = {gesture: 0 for gesture in GESTURES}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["label"] in counts:
                    counts[row["label"]] += 1
    return counts


def draw_hand(frame, points):
    height, width = frame.shape[:2]
    pixels = [(int(x * width), int(y * height)) for x, y, _ in points]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, pixels[start], pixels[end], WHITE, 2)
    for pixel in pixels:
        cv2.circle(frame, pixel, 4, GREEN, -1)


def draw_panel(frame, gesture, recording, counts, target, hand):
    status = "GRABANDO" if recording else "pausa (r para grabar)"
    color = RED if recording else WHITE
    cv2.putText(frame, f"Gesto: {gesture}", (10, 30), FONT, 0.8, GREEN, 2)
    cv2.putText(frame, status, (10, 60), FONT, 0.7, color, 2)
    hand_text = "Sin mano" if hand is None else f"Mano: {hand.handedness}"
    cv2.putText(frame, hand_text, (10, 90), FONT, 0.6, WHITE, 1)
    for i, name in enumerate(GESTURES):
        text = f"{i + 1}. {name}: {counts[name]}/{target}"
        done = counts[name] >= target
        cv2.putText(
            frame, text, (10, 125 + 25 * i), FONT, 0.6, GREEN if done else WHITE, 1
        )


def main():
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    is_new_file = not args.output.exists()
    counts = load_counts(args.output)

    gesture = GESTURES[0]
    recording = False
    frame_index = 0

    camera = Camera()
    detector = HandDetector()
    camera.open()
    try:
        with args.output.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if is_new_file:
                writer.writerow(HEADER)

            while True:
                frame = camera.read()
                hand = detector.detect_hand(frame)
                frame_index += 1

                points = extract_landmarks(hand)
                if points is not None:
                    draw_hand(frame, points)
                    if recording and frame_index % args.every == 0:
                        values = [f"{v:.6f}" for v in points.reshape(-1)]
                        row = [gesture, args.person, hand.handedness, *values]
                        writer.writerow(row)
                        counts[gesture] += 1

                draw_panel(frame, gesture, recording, counts, args.target, hand)
                cv2.imshow("SignaVision - recoleccion", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    recording = not recording
                    f.flush()
                if ord("1") <= key <= ord(str(len(GESTURES))):
                    gesture = GESTURES[key - ord("1")]
                    recording = False
                    f.flush()
    except KeyboardInterrupt:
        print("Interrumpido por teclado.")
    finally:
        camera.release()
        detector.close()
        cv2.destroyAllWindows()

    print("Muestras por gesto:", counts)
    print(f"Guardado en {args.output}")


if __name__ == "__main__":
    main()
