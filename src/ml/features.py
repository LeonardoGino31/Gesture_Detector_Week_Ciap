"""Características de forma de la mano, calculadas dentro del Pipeline del modelo.

El contrato ML <-> CV no cambia: el modelo sigue recibiendo el vector (63,) de
normalize_landmarks. Este paso del Pipeline lo convierte en medidas que dependen
de la forma de la mano y no de la cámara ni de la persona:

- 15 ángulos de articulación (3 por dedo).
- 5 extensiones: distancia punta-muñeca / distancia nudillo-muñeca de cada dedo.
- 8 distancias entre puntas (pulgar contra las demás y entre dedos vecinos).
- 7 medidas de la dirección del pulgar en la imagen (separan fist de thumbs_up).

Con los 63 valores crudos el modelo entrenado con una persona acertaba ~0,69 de
F1 con la otra; con estas características sube a ~0,93.
"""

import numpy as np

# Cadenas de cada dedo: nudillo base -> punta (orden de MediaPipe)
FINGERS = [
    (1, 2, 3, 4),  # pulgar
    (5, 6, 7, 8),  # índice
    (9, 10, 11, 12),  # medio
    (13, 14, 15, 16),  # anular
    (17, 18, 19, 20),  # meñique
]
THUMB_TIP_PAIRS = [(4, 8), (4, 12), (4, 16), (4, 20), (4, 5)]
NEIGHBOR_TIP_PAIRS = [(8, 12), (12, 16), (16, 20)]
THUMB_DIRECTIONS = [(2, 4), (5, 4), (9, 4)]

FEATURE_NAMES = (
    [f"angle_f{f}_j{j}" for f in range(5) for j in range(3)]
    + [f"extension_f{f}" for f in range(5)]
    + [f"dist_{a}_{b}" for a, b in THUMB_TIP_PAIRS + NEIGHBOR_TIP_PAIRS]
    + [f"thumbdir_{a}_{b}_{axis}" for a, b in THUMB_DIRECTIONS for axis in "xy"]
    + ["thumb_above_index"]
)
NUM_SHAPE_FEATURES = len(FEATURE_NAMES)  # 35

_EPS = 1e-8


def _angle(a, b, c):
    """Ángulo en b (radianes) entre los segmentos b->a y b->c, por fila."""
    v1, v2 = a - b, c - b
    norms = np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + _EPS
    cos = (v1 * v2).sum(axis=-1) / norms
    return np.arccos(np.clip(cos, -1.0, 1.0))


def hand_shape_features(X):
    """Convierte vectores normalizados (n, 63) en características de forma (n, 35).

    Espera la salida de normalize_landmarks: puntos centrados en la muñeca y
    escalados. Acepta también un solo vector (63,).
    """
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    points = X.reshape(-1, 21, 3)

    columns = []
    for finger in FINGERS:
        chain = (0, *finger)
        for i in range(1, 4):
            columns.append(
                _angle(
                    points[:, chain[i - 1]],
                    points[:, chain[i]],
                    points[:, chain[i + 1]],
                )
            )
    for finger in FINGERS:
        tip = np.linalg.norm(points[:, finger[3]], axis=-1)
        base = np.linalg.norm(points[:, finger[0]], axis=-1) + _EPS
        columns.append(tip / base)
    for a, b in THUMB_TIP_PAIRS + NEIGHBOR_TIP_PAIRS:
        columns.append(np.linalg.norm(points[:, a] - points[:, b], axis=-1))
    for a, b in THUMB_DIRECTIONS:
        vector = points[:, b, :2] - points[:, a, :2]
        vector = vector / (np.linalg.norm(vector, axis=1, keepdims=True) + _EPS)
        columns.extend([vector[:, 0], vector[:, 1]])
    # y crece hacia abajo: positivo = punta del pulgar por encima del nudillo índice
    columns.append(points[:, 5, 1] - points[:, 4, 1])

    return np.stack(columns, axis=1).astype(np.float32)
