"""Mide el costo de cada etapa de app.py sin webcam (CV-11).

Usa fotogramas sintéticos y las manos reales del dataset, así que se puede
correr en cualquier PC y repetir antes y después de optimizar:

    python -m scripts.benchmark
    python -m scripts.benchmark --frames 300 --sizes 640x480 1280x720

Lo que no mide: la espera de la webcam ni el tiempo de MediaPipe con una mano
real en cámara. Eso se mide con `python app.py --profile`.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.ml.prediction import GesturePredictor
from src.vision.hand_detection import HandDetector

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
COORDS = [f"{axis}{i}" for i in range(21) for axis in "xyz"]


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark sin webcam")
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument(
        "--sizes", nargs="+", default=["640x480", "1280x720", "1920x1080"]
    )
    parser.add_argument("--samples", type=int, default=1000)
    return parser.parse_args()


def load_hands(n):
    df = pd.concat(pd.read_csv(path) for path in sorted(DATA_DIR.glob("*.csv")))
    df = df.sample(min(n, len(df)), random_state=0)
    return df[COORDS].to_numpy(np.float32).reshape(-1, 21, 3)


def ms_per_call(fn, items):
    start = time.perf_counter()
    for item in items:
        fn(item)
    return (time.perf_counter() - start) / len(items) * 1000


def bench_frames(size, frames):
    width, height = (int(v) for v in size.split("x"))
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (31, 31), 0)
    images = [np.roll(base, i, axis=1) for i in range(frames)]

    detector = HandDetector()
    try:
        detector.detect(images[0])  # calentamiento
        flip = ms_per_call(lambda f: cv2.flip(f, 1), images)
        mediapipe = ms_per_call(detector.detect, images)
    finally:
        detector.close()
    return flip, mediapipe


def main():
    args = parse_args()
    hands = load_hands(args.samples)

    predictor = GesturePredictor()
    predictor.predict(hands[0])
    print("Modelo de gestos (por mano):")
    print(f"  predict con rechazo: {ms_per_call(predictor.predict, hands):.2f} ms")
    predictor.reject_scale = None
    print(f"  predict sin rechazo: {ms_per_call(predictor.predict, hands):.2f} ms")

    print("\nCámara y MediaPipe por resolución (sin mano en la imagen):")
    print("  resolución | espejo (ms) | MediaPipe (ms)")
    for size in args.sizes:
        flip, mediapipe = bench_frames(size, args.frames)
        print(f"  {size:>10} | {flip:11.2f} | {mediapipe:14.2f}")


if __name__ == "__main__":
    main()
