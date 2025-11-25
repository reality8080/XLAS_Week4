import cv2
from src.MorphologicalBase import MorphologicalBase

class Erosion(MorphologicalBase):
    """Phép toán Co (Erosion)."""
    def __init__(self, kernel_size=(3, 3), iterations=1, kernel_shape=cv2.MORPH_RECT):
        super().__init__(kernel_size, kernel_shape)
        self.iterations = iterations

    def apply(self, image):
        return cv2.erode(image, self.kernel, iterations=self.iterations)