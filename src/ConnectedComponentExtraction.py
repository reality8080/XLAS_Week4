import numpy as np
import cv2
from src.Basic.Dilation import Dilation


class ConnectedComponentExtraction:
    """3. Trích xuất Thành phần Liên thông (Connected Components) - Dùng phép Giãn lặp."""
    def __init__(self, kernel_size=(3, 3)):
        self.dilation_op = Dilation(kernel_size=kernel_size)

    def apply(self, image, seed_point_coords):
        # X0: Tạo ảnh hạt giống
        seed = np.zeros_like(image, dtype=np.uint8)
        seed[seed_point_coords] = 255
        X_k = seed.copy()

        # Quá trình lặp
        while True:
            # 1. Giãn (Dilate)
            X_k_plus_1 = self.dilation_op.apply(X_k)
            # 2. Giao (AND) với Ảnh Gốc
            X_k_plus_1 = cv2.bitwise_and(X_k_plus_1, image)
            
            if np.array_equal(X_k, X_k_plus_1):
                break
            X_k = X_k_plus_1

        return X_k