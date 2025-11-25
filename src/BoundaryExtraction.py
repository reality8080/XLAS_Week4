from src.MorphologicalBase import MorphologicalBase
from src.Basic.Erosion import Erosion


class BoundaryExtraction(MorphologicalBase):
    """1. Trích xuất Biên (Boundary Extraction) = Gốc - Co."""
    def __init__(self, kernel_size=(3, 3)):
        # Kế thừa lớp cơ sở để tạo kernel
        super().__init__(kernel_size)
        # Khởi tạo phép Co (Erosion)
        self.erosion_op = Erosion(kernel_size=kernel_size) 

    def apply(self, image):
        # Ảnh đã Co
        eroded_img = self.erosion_op.apply(image)
        # Biên = Ảnh Gốc - Ảnh Co
        # Phép trừ trong OpenCV/Numpy cho ảnh nhị phân/grayscale là tối ưu
        boundary = image - eroded_img 
        return boundary