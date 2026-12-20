"""Predicción de gestos con el modelo exportado (ML-12, para CV-07 y CV-08).

Ejemplo:
    from src.ml.prediction import GesturePredictor

    predictor = GesturePredictor()
    label, confidence = predictor.predict(landmarks)  # landmarks: (21, 3)
    # label es None si la confianza no pasa el umbral
"""

from pathlib import Path

import joblib
import numpy as np

from src.ml.preprocessing import normalize_landmarks

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "gesture_model.joblib"


class GesturePredictor:
    def __init__(self, model_path=DEFAULT_MODEL, threshold=0.6):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        self.model = joblib.load(model_path)
        self.labels = list(self.model.classes_)
        self.threshold = threshold

    def predict_proba(self, landmarks):
        """Probabilidad de cada gesto, como dict {etiqueta: prob}."""
        features = normalize_landmarks(landmarks).reshape(1, -1)
        probs = self.model.predict_proba(features)[0]
        return dict(zip(self.labels, probs.tolist()))

    def predict(self, landmarks):
        """Devuelve (etiqueta, confianza). Etiqueta None si no pasa el umbral."""
        probs = self.predict_proba(landmarks)
        label = max(probs, key=probs.get)
        confidence = probs[label]
        if confidence < self.threshold:
            return None, confidence
        return label, confidence


def predict_batch(model, landmarks_list):
    """Predice varias manos a la vez con un modelo ya cargado."""
    X = np.vstack([normalize_landmarks(points) for points in landmarks_list])
    return model.predict(X)
