import numpy as np
import cv2
class ConvexHull:
    """4. Bao Lồi (Convex Hull) - Dùng hàm tối ưu của OpenCV."""
    def apply(self, image):
        # 1. Tối ưu: Tìm contours (đường bao)
        contours, _ = cv2.findContours(image.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return np.zeros_like(image)

        # 2. Lấy đường bao lớn nhất (hoặc hợp tất cả)
        # Ở đây ta hợp tất cả các contours thành một tập điểm để tìm bao lồi chung
        all_points = np.concatenate(contours)
        
        # 3. Tối ưu: Tính toán bao lồi
        hull = cv2.convexHull(all_points)

        # 4. Vẽ bao lồi lên ảnh mới
        hull_img = np.zeros_like(image)
        # Tô đầy (-1) bao lồi
        cv2.drawContours(hull_img, [hull], 0, 255, -1) 
        return hull_img