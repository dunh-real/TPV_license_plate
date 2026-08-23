 # Hệ thống Nhận Diện Biển Số Xe (License Plate Recognition)

 Hệ thống này sử dụng AI để phát hiện và nhận dạng biển số xe, hướng tới ứng dụng quản lý khu vực đỗ xe trong khu công nghiệp.

 ## Mục tiêu

 - Tự động phát hiện vùng biển số trên ảnh đầu vào (bằng YOLOv8n) và cắt ảnh vùng biển số.
 - Trích xuất ký tự trên biển số từ ảnh đã crop bằng `vietocr`.

 ## Tính năng chính

 - Phát hiện và crop vùng biển số trong ảnh bằng `YOLOv8n`.
 - Nhận dạng ký tự trên ảnh biển số đã crop bằng `vietocr` (`vgg_transformer`).
 - Pipeline dễ mở rộng: load ảnh → detect & crop → OCR → trả về chuỗi kết quả.

 ## Kiến trúc & Công nghệ

 - Ngôn ngữ: Python (tương thích Python 3.12 theo `.python-version`).
 - Object detection: `ultralytics` (YOLOv8) — wrapper ở [models/yolov8.py](models/yolov8.py).
 - OCR: `vietocr` (mô hình `vgg_transformer`).
 - Xử lý ảnh: `opencv-python`, `Pillow`, `numpy`.
 - Quản lý phụ thuộc: `pyproject.toml`.

 Xem chi tiết dependencies: [pyproject.toml](pyproject.toml)

 ## Cấu trúc thư mục

 - `main.py` — script runner minh họa pipeline detect → crop → OCR.
 - `models/` — chứa wrapper và model weights:
   - `models/yolov8.py` — wrapper cho YOLOv8.
   - `best.pt`, `yolov8n.pt`, `license_plate_detection.pt` — weights (binary).
 - `src/services/` — logic chính:
   - `src/services/license_crop.py` — `LicensePlateDetector` (load image, detect & crop).
   - `src/services/get_characters.py` — `LicensePlateRecognizer` (vietocr wrapper).

 ## Cách thức hoạt động (Overview)

 1. `LicensePlateDetector` khởi tạo model YOLOv8 từ file weight (ví dụ `models/best.pt`).
 2. Gọi `detect_and_crop(image)` để lấy các bounding boxes và cắt từng biển số.
 3. Với mỗi crop, chuyển sang `PIL.Image` và gọi `vietocr.Predictor.predict()` để nhận chuỗi ký tự.
 4. `main.py` minh họa cách kết hợp hai bước trên để in hoặc lưu kết quả.

 ## Cài đặt

 1. Tạo virtualenv và kích hoạt (Windows):

 ```powershell
 python -m venv .venv
 .venv\Scripts\activate
 python -m pip install --upgrade pip
 ```

 2. Cài dependencies (từ `pyproject.toml` hoặc dùng `pip`):

 ```powershell hay command prompt cái gì cũng được, nhưng mà anh m thích dùng command prompt
 pip install -r requirements.txt    # Nếu bạn tạo file requirements
 # dùng uv cho nhanh nhé em
 # đầu tiên là tạo uv env
 uv init
 uv venv --python 3.12.10
 # rồi cài all dependencies
 uv sync
 # hoặc cài trực tiếp các package chính:
 pip install ultralytics vietocr opencv-python pillow numpy
 ```

 Lưu ý: `vietocr` có thể yêu cầu cấu hình thêm (các models, fonts, v.v.) tuỳ phiên bản.

 ## Sử dụng nhanh

 1. Đặt file weight YOLO vào `models/best.pt` (hoặc sửa `model_path` trong `main.py`).
 2. Chỉnh `img_path` trong `main.py` hoặc thay `main.py` để nhận tham số dòng lệnh.
 3. Chạy:

 ```powershell
 python main.py
 ```

 Kết quả: `main.py` sẽ đọc ảnh, detect & crop biển số, chạy OCR trên từng crop và in kết quả.

 ## Cấu hình

 - Thay đường dẫn model: khởi tạo `LicensePlateDetector(model_path='models/best.pt')`.
 - Thay device cho OCR: `LicensePlateRecognizer(config_name='vgg_transformer', device='cpu')` — đổi `device` thành `cuda` nếu dùng GPU.

 ## Gợi ý tối ưu & mở rộng

 - Tiền xử lý crop: cân bằng sáng, tăng tương phản, deskew để cải thiện OCR.
 - Thiết kế cơ chế lọc theo confidence từ YOLO để loại bỏ false positives.
 - Lưu kết quả vào JSON hoặc cơ sở dữ liệu (ví dụ SQLite) để tích hợp hệ thống ra-vào.
 - Thêm CLI (argparse) hoặc API (FastAPI/Flask) để tích hợp dịch vụ.

 ## Lưu ý

 - Độ chính xác phụ thuộc vào chất lượng dữ liệu huấn luyện YOLO (góc chụp, kiểu biển, ánh sáng).
 - Kiểm tra tương thích các phiên bản thư viện (như `ultralytics`, `vietocr`) với Python 3.12.

 ## Contributing

 - Dũng Lê AKA Một mình tao chấp hết :vv