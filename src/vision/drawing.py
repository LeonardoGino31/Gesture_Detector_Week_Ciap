import cv2

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
RED = (0, 0, 255)
GREEN = (0, 255, 0)

# Pares de landmarks que forman los huesos de la mano (numeración de MediaPipe)
# fmt: off
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),                   # pulgar
    (0, 5), (5, 6), (6, 7), (7, 8),                   # índice
    (5, 9), (9, 10), (10, 11), (11, 12),              # medio
    (9, 13), (13, 14), (14, 15), (15, 16),            # anular
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # meñique y palma
]
# fmt: on


def to_pixels(landmarks, frame):
    """Convierte landmarks normalizados (0-1) a píxeles de la imagen."""
    height, width = frame.shape[:2]
    return [(int(p.x * width), int(p.y * height)) for p in landmarks]


def draw_landmarks(frame, landmarks, show_ids=False):
    """Dibuja el esqueleto de la mano sobre frame (lo modifica directamente)."""
    points = to_pixels(landmarks, frame)

    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], WHITE, 2)

    for i, point in enumerate(points):
        cv2.circle(frame, point, 5, RED, -1)
        if show_ids:
            x, y = point
            cv2.putText(frame, str(i), (x + 5, y - 5), FONT, 0.5, GREEN, 1)
