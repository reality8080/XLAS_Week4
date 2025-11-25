from src.MorphologicalBase import MorphologicalBase
import cv2

class Opening(MorphologicalBase):
    """Phép toán Mở (Opening) = Co sau đó Giãn."""
    def __init__(self, kernel_size=(3, 3), kernel_shape=cv2.MORPH_RECT):
        super().__init__(kernel_size, kernel_shape)
        
    def apply(self, image):
        return cv2.morphologyEx(image, cv2.MORPH_OPEN, self.kernel)