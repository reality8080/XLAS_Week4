from src.MorphologicalBase import MorphologicalBase
from src.Basic.Dilation import Dilation
import cv2
import numpy as np


class RegionFilling:
    """Lấp đầy Vùng (Region Filling) - Dùng phép Giãn lặp."""
    def __init__(self, kernel_size=(3, 3)):
        self.dilation_op = Dilation(kernel_size=kernel_size)

    def apply(self, image, seed_point_coords):
        if image.dtype != np.uint8 or len(image.shape) > 2:
            raise ValueError("Region Filling yêu cầu ảnh grayscale/nhị phân (np.uint8).")
            
        A_c = cv2.bitwise_not(image) 
        seed = np.zeros_like(image, dtype=np.uint8)
        seed[seed_point_coords] = 255 
        X_k = seed.copy()

        while True:
            X_k_plus_1 = self.dilation_op.apply(X_k)
            X_k_plus_1 = cv2.bitwise_and(X_k_plus_1, A_c)
            if np.array_equal(X_k, X_k_plus_1):
                break
            X_k = X_k_plus_1
        filled_region = X_k
        filled_img = cv2.bitwise_or(image, filled_region)
        return filled_img