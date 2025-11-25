# main_object_detection_fixed.py (Phiên bản SỬA LỖI - Nhận diện & Diện Tích CHÍNH XÁC)
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Import classes (giả sử đường dẫn src đúng)
from src.RegionFilling import RegionFilling
from src.BoundaryExtraction import BoundaryExtraction
from src.ConvexHull import ConvexHull

def flood_fill_holes(binary_image):
    """Lấp đầy tất cả lỗ trong đối tượng 255 bằng cv2.floodFill"""
    # 1. Tạo một biên (padding) để đảm bảo seed point luôn là nền (0)
    h, w = binary_image.shape[:2]
    mask = np.zeros((h + 2, w + 2), np.uint8) # Mask cho floodFill
    
    # 2. Đảo ngược ảnh: Nền (0) thành 255, Đối tượng (255) thành 0. Lỗ (0) vẫn là 0.
    # Mục tiêu là lấp đầy vùng 0 (là lỗ và đối tượng) từ điểm mầm 255 (là nền ngoài)
    inverted_img = cv2.bitwise_not(binary_image) 
    
    # 3. Điểm mầm: (0, 0) - Luôn là nền ngoài
    cv2.floodFill(inverted_img, mask, (0, 0), 255)
    
    # 4. Đảo ngược lại: Nền (255) thành 0. Đối tượng + Lỗ đã lấp (0) thành 255.
    filled_image = cv2.bitwise_not(inverted_img)
    return filled_image

# Ví dụ áp dụng:
# filled_img = flood_fill_holes(original_binary_image)

def detect_and_analyze_objects_fixed(binary_image_path, kernel_size=(15, 15), min_area_threshold=500):
    """
    Phiên bản SỬA: Lấp đầy TỔNG QUÁT bằng flood_fill_holes, sau đó Đếm chính xác số lượng & diện tích.
    """
    # 1. Đọc ảnh (Giữ nguyên)
    img = cv2.imread(binary_image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        # Nếu không có file, tạo ảnh mẫu để demo (nhiều hình tròn có lỗ)
        print("Tạo ảnh mẫu để demo (thay bằng ảnh thật của bạn).")
        img = np.zeros((400, 600), dtype=np.uint8)
        centers = [(50,50), (150,50), (250,50), (350,50), (50,250), (150,250), (250,250), (350,250)]
        radii = [30, 25, 35, 20, 28, 32, 22, 26]
        for cx, cy, r in zip(centers, radii):
            cv2.circle(img, (cx, cy), r, 255, -1)  # Đối tượng trắng
            cv2.circle(img, (cx, cy), r-8, 0, -1)   # Lỗ đen lớn
        cv2.imwrite('demo_sample.png', img)  # Lưu để xem
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    original = binary.copy()

    # 2. Tạo biên nền (Giữ nguyên)
    

    # =================================================================
    # 3. & 4. LẤP ĐẦY TỔNG QUÁT TẤT CẢ CÁC LỖ BẰNG flood_fill_holes
    # Bỏ qua bước Đánh nhãn TRƯỚC và vòng lặp phức tạp để tìm/lấp từng lỗ
    # =================================================================
    filled = flood_fill_holes(binary) 
    boundary_extractor = BoundaryExtraction(kernel_size=kernel_size)
    boundary = boundary_extractor.apply(filled)
    # In ra số đối tượng trước lấp đầy (có thể hơi khác so với code gốc vì flood_fill có thể merge)
    num_labels_pre, _ = cv2.connectedComponents(binary, connectivity=8)
    print(f"Số đối tượng TRƯỚC lấp đầy: {num_labels_pre - 1}")

    # 5. Đánh nhãn LẠI sau lấp đầy & tính diện tích (Giữ nguyên logic gốc)
    num_labels_post, labels_post = cv2.connectedComponents(filled, connectivity=8)
    areas = [np.sum(labels_post == i) for i in range(1, num_labels_post) if np.sum(labels_post == i) >= min_area_threshold]
    valid_labels = [i for i in range(1, num_labels_post) if np.sum(labels_post == i) >= min_area_threshold]

    total_area = sum(areas)
    avg_area = np.mean(areas) if areas else 0
    print(f"Số đối tượng SAU lấp đầy & lọc: {len(areas)}")
    print(f"Tổng diện tích: {total_area}, Trung bình: {avg_area:.0f}")

    # 6. Hiển thị kết quả (Giữ nguyên)
    result_colored = np.zeros((filled.shape[0], filled.shape[1], 3), dtype=np.uint8)
    np.random.seed(42)
    for idx, label in enumerate(valid_labels):
        color = tuple(np.random.randint(60, 256, 3).tolist())
        mask = (labels_post == label)
        result_colored[mask] = color
        # Thêm text
        contours, _ = cv2.findContours((mask * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            M = cv2.moments(contours[0])
            if M["m00"] > 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                cv2.putText(result_colored, f"{idx+1}: {areas[idx]}px", (cX-40, cY),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Giữ viền nền (đen)
    result_colored[boundary == 255] = (0, 0, 0)

    # 7. Vẽ biểu đồ (Giữ nguyên)
    plt.figure(figsize=(16, 10))
    plt.subplot(2, 3, 1); plt.imshow(original, cmap='gray'); plt.title("Gốc"); plt.axis('off')
    plt.subplot(2, 3, 2); plt.imshow(boundary, cmap='gray'); plt.title("Biên Nền"); plt.axis('off')
    plt.subplot(2, 3, 3); plt.imshow(filled, cmap='gray'); plt.title("Sau Lấp Đầy (Tổng Quát)"); plt.axis('off')
    plt.subplot(2, 3, 4); plt.imshow(cv2.cvtColor(result_colored, cv2.COLOR_BGR2RGB)); plt.title("Đối Tượng (Màu + Diện Tích)"); plt.axis('off')
    
    plt.subplot(2, 3, 5)
    if areas:
        plt.bar(range(1, len(areas)+1), areas, color='coral', edgecolor='black')
        plt.title("Phân Bố Diện Tích (Chính Xác)"); plt.xlabel("Đối Tượng"); plt.ylabel("Diện Tích (px)")
    plt.axis('off') if not areas else None
    
    # Thống kê
    plt.subplot(2, 3, 6)
    stats = f"Số đối tượng: {len(areas)}\nTổng: {total_area} px\nTB: {avg_area:.0f} px"
    plt.text(0.1, 0.5, stats, fontsize=14); plt.title("Thống Kê"); plt.axis('off')
    
    plt.tight_layout(); plt.show()

    # In chi tiết
    print("\n" + "="*50)
    print("DIỆN TÍCH TỪNG ĐỐI TƯỢNG (SAU LẤP ĐẦY):")
    for i, area in enumerate(areas, 1):
        print(f"Đối tượng {i}: {area} px")

    return filled, areas, result_colored


# Chạy
if __name__ == "__main__":
    IMAGE_PATH = "image.png"  # Thay bằng ảnh của bạn
    result = detect_and_analyze_objects_fixed(IMAGE_PATH, min_area_threshold=200)  # Giảm ngưỡng nếu đối tượng nhỏ