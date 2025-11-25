from src.MorphologicalBase import MorphologicalBase
import cv2

class Closing(MorphologicalBase):
    """Phép toán Đóng (Closing) = Giãn sau đó Co."""
    def __init__(self, kernel_size=(3, 3), kernel_shape=cv2.MORPH_RECT):
        super().__init__(kernel_size, kernel_shape)

    def apply(self, image):
        return cv2.morphologyEx(image, cv2.MORPH_CLOSE, self.kernel)