import numpy as np
import cv2

class MorphologicalBase:
    """Class cơ sở cho các phép toán hình thái học."""
    def __init__(self, kernel_size=(3, 3), kernel_shape=cv2.MORPH_RECT):
        self.kernel = cv2.getStructuringElement(kernel_shape, kernel_size)
        self.kernel_size = kernel_size

    def apply(self, image):
        raise NotImplementedError("Phương thức 'apply' cần được triển khai.")