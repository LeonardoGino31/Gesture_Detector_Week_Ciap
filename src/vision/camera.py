import sys

import cv2


class CameraNotAvailableError(Exception):
    """La cámara no se pudo abrir."""


class FrameReadError(Exception):
    """La cámara está abierta pero no se pudo leer un fotograma."""


class Camera:
    def __init__(self, indice=0):
        self.indice = indice
        self.cap = None  # se asigna en open()

    def open(self):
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

    def read(self):
        if self.cap is None:
            raise RuntimeError("Camera is not open. Call open() first.")

        ok, frame = self.cap.read()
        if not ok:
            raise FrameReadError(
                "Failed to read from camera. "
                "Please check if the camera is functioning properly."
            )
        return frame

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


if __name__ == "__main__":
    camera = Camera()
    camera.open()  
    try:
        while True:
            frame = camera.read()
            frame = cv2.flip(frame, 1) 
            cv2.imshow("Camera", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        print("Keyboard interrupt received. Exiting...")
    finally:
        camera.release()
        cv2.destroyAllWindows()
