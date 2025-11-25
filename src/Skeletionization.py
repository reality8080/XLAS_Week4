import cv2
import numpy as np
from src.Basic.Erosion import Erosion
from src.Basic.Opening import Opening


class Skeletonization:
    """7. Bộ Xương (Skeletonization) - Dùng phép Co và Mở lặp."""
    def __init__(self, kernel_size=(3, 3)):
        self.erosion_op = Erosion(kernel_size=kernel_size)
        self.opening_op = Opening(kernel_size=kernel_size)

    def apply(self, image):
        img_skeleton = np.zeros_like(image)
        img_temp = image.copy()

        while True:
            # 1. Co (Erosion)
            eroded = self.erosion_op.apply(img_temp)
            # 2. Mở (Opening)
            opened = self.opening_op.apply(eroded)
            
            # Bộ xương = Co - Mở(Co)
            temp_skeleton = eroded - opened
            
            # Hợp với bộ xương hiện tại
            img_skeleton = cv2.bitwise_or(img_skeleton, temp_skeleton)
            
            # Cập nhật ảnh tạm thời
            img_temp = eroded.copy()
            
            # Điều kiện dừng: khi ảnh bị co trở nên rỗng
            if np.sum(img_temp) == 0:
                break

        return img_skeleton