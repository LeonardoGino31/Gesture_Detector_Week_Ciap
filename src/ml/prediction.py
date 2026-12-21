"""Predicción de gestos con el modelo exportado (ML-12, para CV-07 y CV-08).

Ejemplo:
    from src.ml.prediction import GesturePredictor

    predictor = GesturePredictor()
    label, confidence = predictor.predict(landmarks)  # landmarks: (21, 3)
    # label es None si no es ninguno de los 5 gestos

Una predicción se rechaza ("no reconocido") por cualquiera de dos motivos:
1. La confianza del modelo es menor que `threshold` (0.8 por defecto).
2. La mano está demasiado lejos de todo lo que el modelo vio al entrenar:
   distancia media a los 5 vecinos más cercanos mayor que el umbral calibrado
   por training.py multiplicado por `reject_scale`. Esto es lo que detecta las
   poses raras, porque la confianza sola casi nunca baja.
"""

from pathlib import Path

import joblib
import numpy as np

from src.ml.preprocessing import normalize_landmarks

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
DEFAULT_MODEL = MODELS_DIR / "gesture_model.joblib"
REJECTOR_NAME = "gesture_rejector.joblib"


class GesturePredictor:
    def __init__(self, model_path=DEFAULT_MODEL, threshold=0.8, reject_scale=1.25):
        """
        Args:
            model_path: ruta del Pipeline exportado por training.py.
            threshold: confianza mínima (0-1).
            reject_scale: margen sobre el umbral de distancia. Más alto = acepta
                más (mejor para personas nuevas, peor para rechazar poses raras).
                None desactiva el rechazo por distancia.
        """
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        self.model = joblib.load(model_path)
        self.labels = list(self.model.classes_)
        self.threshold = threshold
        self.reject_scale = reject_scale

        rejector_path = model_path.with_name(REJECTOR_NAME)
        self.rejector = joblib.load(rejector_path) if rejector_path.exists() else None
        self.last_distance = None

    def _features(self, landmarks):
        return normalize_landmarks(landmarks).reshape(1, -1)

    def _transform(self, landmarks):
        """Normaliza y pasa la mano por todo el Pipeline menos el clasificador."""
        return self.model[:-1].transform(self._features(landmarks))

    def _distance(self, transformed):
        dist, _ = self.rejector["nn"].kneighbors(transformed)
        return float(dist.mean())

    def _is_known(self, transformed):
        if self.rejector is None or self.reject_scale is None:
            self.last_distance = None
            return True
        self.last_distance = self._distance(transformed)
        return self.last_distance <= self.rejector["threshold"] * self.reject_scale

    def distance(self, landmarks):
        """Distancia de la mano a los ejemplos de entrenamiento (None sin rechazo)."""
        if self.rejector is None:
            return None
        return self._distance(self._transform(landmarks))

    def is_known_pose(self, landmarks):
        """False si la mano no se parece a ninguno de los gestos entrenados."""
        return self._is_known(self._transform(landmarks))

    def predict_proba(self, landmarks):
        """Probabilidad de cada gesto, como dict {etiqueta: prob}."""
        probs = self.model[-1].predict_proba(self._transform(landmarks))[0]
        return dict(zip(self.labels, probs.tolist()))

    def predict(self, landmarks):
        """Devuelve (etiqueta, confianza). Etiqueta None si se rechaza.

        Las características se calculan una sola vez y se usan tanto para el
        clasificador como para el rechazo por distancia (CV-11).
        """
        transformed = self._transform(landmarks)
        probs = self.model[-1].predict_proba(transformed)[0]
        best = int(np.argmax(probs))
        label, confidence = self.labels[best], float(probs[best])
        if confidence < self.threshold or not self._is_known(transformed):
            return None, confidence
        return label, confidence


def predict_batch(model, landmarks_list):
    """Predice varias manos a la vez con un modelo ya cargado."""
    X = np.vstack([normalize_landmarks(points) for points in landmarks_list])
    return model.predict(X)
