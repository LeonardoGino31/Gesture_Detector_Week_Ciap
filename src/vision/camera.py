import sys

import cv2


class CameraNotAvailableError(Exception):
    """La cámara no se pudo abrir."""


class FrameReadError(Exception):
    """La cámara está abierta pero no se pudo leer un fotograma."""


class Camera:
    def __init__(self, indice=0, mirror=True, width=None, height=None):
        self.indice = indice
        self.mirror = mirror  # efecto espejo; debe coincidir con el del dataset
        # Resolución pedida a la webcam. None deja la de la cámara, que es con la
        # que se grabó el dataset: cambiar la proporción (4:3 o 16:9) cambia
        # los landmarks normalizados.
        self.width = width
        self.height = height
        self.cap = None  # se asigna en open()

    def open(self):
        # CAP_DSHOW solo existe en Windows; en otros sistemas se usa el backend
        # por defecto
        if sys.platform == "win32":
            self.cap = cv2.VideoCapture(self.indice, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(self.indice)

        if not self.cap.isOpened():
            self.cap = None
            raise CameraNotAvailableError(
                "Camera is not available. "
                "Please check if the camera is connected and try again."
            )

        if self.width is not None:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height is not None:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

    def read(self):
        if self.cap is None:
            raise RuntimeError("Camera is not open. Call open() first.")

        ok, frame = self.cap.read()
        if not ok:
            raise FrameReadError(
                "Failed to read from camera. "
                "Please check if the camera is functioning properly."
            )

        if self.mirror:
            frame = cv2.flip(frame, 1)
        return frame

    def release(self):
        # Seguro de llamar varias veces o sin haber abierto
        if self.cap is not None:
            self.cap.release()
            self.cap = None


if __name__ == "__main__":
    camera = Camera()
    camera.open()  # fuera del try: si falla, no hay nada que liberar
    try:
        while True:
            frame = camera.read()
            cv2.imshow("Camera", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        print("Keyboard interrupt received. Exiting...")
    finally:
        camera.release()
        cv2.destroyAllWindows()
