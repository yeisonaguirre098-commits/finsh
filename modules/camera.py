
import cv2

class Camera:

    def __init__(self, index=0):
        self.camera = cv2.VideoCapture(index)

    def read(self):
        return self.camera.read()

    def release(self):
        self.camera.release()
