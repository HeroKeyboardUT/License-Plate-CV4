# Hệ Thống Nhận Diện Biển Số Xe (License Plate Recognition)

## 1. Chủ Đề Bài Toán
Dự án này tập trung vào bài toán **Nhận diện biển số xe máy (License Plate Recognition - LPR)** từ hình ảnh và video camera giao thông tĩnh. Đây là một bài toán cốt lõi trong lĩnh vực Thị giác máy tính (Computer Vision), ứng dụng rộng rãi trong hệ thống bãi đỗ xe thông minh, thu phí tự động và quản lý giao thông.

Mục tiêu của dự án là xây dựng một 파i-pline trích xuất chuỗi ký tự trên biển số xe với độ chính xác cao, đồng thời định dạng đầu ra theo chuẩn thống nhất (VD: `59C1-65331`).

---

## 2. Cách Tiếp Cận
Dự án áp dụng và đánh giá chéo 2 phương pháp tiếp cận khác nhau để giải quyết bài toán dò tìm (Detection), kết hợp chung với một Pipeline nhận diện ký tự (OCR) hiện đại.

*   **Hướng 1: Phương pháp Deep Learning (YOLOv8 + PARSeq)**
    Sử dụng mạng nơ-ron tích chập (CNN) được huấn luyện trước (YOLOv8) để phát hiện trực tiếp tọa độ hộp bao (bounding box) của biển số. Phương pháp này có độ chính xác và tính ổn định cực cao trong mọi điều kiện ánh sáng.

*   **Hướng 2: Phương pháp Computer Vision Truyền thống (Traditional CV + PARSeq)**
    Sử dụng các thuật toán xử lý ảnh kinh điển (Lọc nhiễu, Dò biên, Hình thái học) để tìm ra các "vùng chữ nhật" có khả năng là biển số. Phương pháp này giúp hiểu rõ bản chất của xử lý ảnh số nhưng dễ bị nhiễu bởi môi trường thực tế (đèn xe, chữ nổi trên cản xe).

---

## 3. Chi Tiết Kiến Trúc

### 3.1. Pipeline YOLO (Trí tuệ nhân tạo)
1. **Phát hiện (Detection):** Ảnh đầu vào được đưa qua model YOLOv8 (`models/license_plate.pt`). YOLO ngay lập tức trả về các hộp giới hạn chứa biển số.
2. **Tiền xử lý & Cắt ảnh (Crop):** Vùng ảnh chứa biển số được cắt ra.
3. **Lọc nhiễu & Cân bằng sáng:** Áp dụng Gaussian Blur và CLAHE (Contrast Limited Adaptive Histogram Equalization) để làm rõ nét chữ.
4. **Warp Perspective:** Tìm 4 góc của biển số và thực hiện phép biến đổi phối cảnh (Perspective Transform) để nắn thẳng biển số nếu xe nằm nghiêng.
5. **Nhận diện chữ (OCR):** Đưa ảnh biển số đã nắn thẳng vào mạng **PARSeq** (Scene Text Recognition) để đọc ra chuỗi ký tự. Định dạng lại thành mẫu `XXXX-YYYY`.

### 3.2. Pipeline Traditional CV (Xử lý ảnh truyền thống)
1. **Tiền xử lý (Preprocessing):** Chuyển ảnh màu BGR sang Grayscale và dùng Gaussian Blur khử nhiễu.
2. **Dò biên dọc (Vertical Edge Detection):** Áp dụng bộ lọc `Sobel X`. Ký tự trên biển số tạo ra rất nhiều cạnh dọc đứng xếp sát nhau.
3. **Phân ngưỡng (Otsu Threshold):** Chuyển ảnh Gradient Sobel về nhị phân đen/trắng một cách linh hoạt, tạo ra các dải vệt trắng ở nơi có ký tự.
4. **Phép toán hình thái học (Morphology):** 
   - Dùng phép `Close` với kernel dẹt (ví dụ: `17x4`) để "nối" các ký tự lại với nhau thành một vệt chữ nhật nằm ngang.
   - Dùng phép `Open` để loại bỏ các điểm nhiễu liti trên ảnh.
5. **Trích xuất viền (Find Contours):** Tìm các đa giác bao quanh các vệt trắng.
6. **Lọc Heuristic:** Chỉ giữ lại các Contour có tỷ lệ khung (Aspect Ratio) từ `1.0` đến `5.5`, độ đặc (Extent) > 0.45 và diện tích không quá 40% khung hình để loại bỏ nhiễu.
7. **Khoanh vùng và OCR:** Chọn Contour có điểm số tốt nhất (nằm gần trung tâm, khối đặc), cắt vùng ảnh và đưa vào các bước tương tự bước 3,4,5 của Pipeline YOLO ở trên.

---

## 4. Cấu Trúc Thư Mục

```text
BTL4/
│
├── assets/                 # Thư mục lưu video/ảnh test gốc
├── data/
│   ├── greenParking_dataset/   # Dataset chứa ảnh test/val
│   ├── test_labels.json        # Ground truth nhãn tập Test
│   └── valid_labels.json       # Ground truth nhãn tập Validation
├── models/
│   └── license_plate.pt        # Trọng số model YOLO phát hiện biển số
├── results/
│   ├── output_failed/          # Nơi xuất ảnh nhận diện sai khi chạy mode đánh giá
│   └── report_images/          # Nơi lưu các bước xử lý ảnh trung gian
├── src/
│   ├── detection.py            # Code khởi tạo YOLODetector và TraditionalCVDetector
│   ├── geometry.py             # Các hàm tìm góc (corners) và nắn thẳng ảnh (warp)
│   ├── ocr.py                  # Code nhận diện chữ sử dụng thư viện PARSeq
│   ├── preprocessing.py        # Các hàm xử lý sáng/tối, đổi màu, lọc nhiễu
│   └── utils.py                # Hàm đa dụng: NMS, format_plate, vẽ box
├── main.py                     # Entry point chính chạy hệ thống
└── requirements.txt            # Danh sách thư viện Python
```

---

## 5. Hướng Dẫn Chạy Hệ Thống

Để chạy nhận diện cho một **ảnh lẻ hoặc video đơn**, bạn sử dụng các cờ `--input` (đầu vào), `--output` (nơi lưu) và `--method` (chọn thuật toán: `yolo` hoặc `cv`).
*(Toàn bộ các bước xử lý không gian cho ảnh lẻ sẽ được lưu vào thư mục `results/report_images/`)*

**Cách 1: Nhận diện ảnh tĩnh bằng OpenCV**
```bash
python main.py --input data\greenParking_dataset\test\0006_06797_b.jpg --output results/output.jpg --method cv
```

**Cách 2: Xử lý file Video bằng YOLO**
Lưu video giao thông của bạn (vd: `sample.mp4`) vào thư mục `data\raw\` (hoặc bất kỳ đâu).
```bash
python main.py --input data\raw\sample.mp4 --output results/video_out.mp4 --method yolo
```

---

## 6. Đánh Giá Tự Động (Evaluation Mode)

Để báo cáo và so sánh hiệu suất giữa 2 thuật toán, file `main.py` tích hợp sẵn module đánh giá hàng loạt tính toán tự động các chỉ số: **Accuracy, Precision, Recall, F1-Score**. Các mẫu ảnh phát hiện hoặc nhận diện sai sẽ tự động được lưu r`a thư mục `results/output_failed/` kèm theo nhãn Ground Truth và kết quả Predict trên tên file.

**Chạy đánh giá trên tập Test:**
```bash
python main.py --mode test
```

**Chạy đánh giá trên tập Validation (Có giới hạn 20 ảnh):**
```bash
python main.py --mode val --limit 20
```
