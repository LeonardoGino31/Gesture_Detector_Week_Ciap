"""Preprocesamiento compartido entre entrenamiento (ML) y tiempo real (CV).

Contrato ML <-> CV:
- Entrada: np.ndarray (21, 3) float32, lo que devuelve
  src.vision.feature_extraction.extract_landmarks() (orden de MediaPipe).
- Salida: vector (63,) aplanado como x0, y0, z0, x1, y1, z1, ...
- Normalización (solo geométrica): se resta la muñeca (punto 0) y se divide
  para la distancia muñeca -> nudillo del dedo medio (punto 9). El
  StandardScaler va dentro del Pipeline de sklearn junto con el modelo.
- La mano izquierda NO se trata aquí: en entrenamiento se aumenta el set de train
  con muestras espejadas (ver mirror_features).
"""

import numpy as np

GESTURES = ["fist", "palm", "thumbs_up", "peace", "ok"]

NUM_LANDMARKS = 21
NUM_COORDS = 3
FEATURE_DIM = NUM_LANDMARKS * NUM_COORDS  # 63

WRIST = 0
MIDDLE_MCP = 9

# Columnas crudas del CSV: x0, y0, z0, x1, y1, z1, ..., x20, y20, z20
RAW_COLUMNS = [f"{axis}{i}" for i in range(NUM_LANDMARKS) for axis in ("x", "y", "z")]


def normalize_landmarks(landmarks) -> np.ndarray:
    """Convierte 21 landmarks crudos en el vector normalizado de 63 valores.

    Args:
        landmarks: array-like de forma (21, 3) o (63,) en el orden de MediaPipe.

    Returns:
        np.ndarray float32 de forma (63,).

    Raises:
        ValueError: si la forma no es válida o la mano tiene escala cero.
    """
    points = np.asarray(landmarks, dtype=np.float32)
    if points.shape == (FEATURE_DIM,):
        points = points.reshape(NUM_LANDMARKS, NUM_COORDS)
    if points.shape != (NUM_LANDMARKS, NUM_COORDS):
        raise ValueError(
            f"Se esperaba forma (21, 3) o (63,), se recibió {points.shape}"
        )

    centered = points - points[WRIST]
    scale = np.linalg.norm(centered[MIDDLE_MCP])
    if scale < 1e-6:
        raise ValueError("Escala cero: la muñeca y el punto 9 coinciden")

    return (centered / scale).reshape(-1)


def mirror_features(features) -> np.ndarray:
    """Espeja un vector ya normalizado (x -> -x) para simular la otra mano.

    Solo es válido después de normalize_landmarks, porque necesita que los
    puntos estén centrados en la muñeca. Acepta un vector (63,) o una matriz
    (n, 63).
    """
    mirrored = np.array(features, dtype=np.float32, copy=True)
    mirrored[..., 0::NUM_COORDS] *= -1
    return mirrored
