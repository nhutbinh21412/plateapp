# AGENTS.md — `nd_biensoxe` (`plate_app`)

Hướng dẫn làm việc cho AI coding agents trong dự án nhận diện biển số xe Việt Nam (`plate_app/`).

---

## 1. Tổng quan dự án

- **Pipeline lõi**: `Video/Image/Camera -> YOLOv8 (detect/track) -> OpenCV (crop & preprocess) -> OCR (fast-plate-ocr / EasyOCR) -> Hậu xử lý định dạng biển số VN -> Streamlit UI`.
- **Các file chính**:
  - `plate_app/plate_recognizer.py`: Lõi phát hiện biển số (`PlateRecognizer`), OCR (`OCREngine`), gộp box (`merge_boxes`), hậu xử lý (`fix_plate`, `format_plate`, `is_valid`), và vẽ kết quả (`draw_results`).
  - `plate_app/app.py`: Giao diện Streamlit (Ảnh, Video, Camera).
  - `plate_app/train.py`, `plate_app/data.yaml`: Huấn luyện YOLOv8.

---

## 2. Ponytail Ruleset (`DietrichGebert/ponytail`)

> *"Think like the laziest senior dev in the room. The best code is the code you never wrote."*

Trước khi viết bất kỳ dòng code mới nào hoặc thêm dependency, agent **bắt buộc** đi qua **Decision Ladder** theo thứ tự:

1. **YAGNI (You Aren't Gonna Need It)**: Tính năng/abstraction này có thực sự cần thiết cho yêu cầu hiện tại không? Nếu không, bỏ qua.
2. **Reuse**: Trong codebase đã có hàm/class/logic tương tự chưa? Dùng lại thay vì viết mới.
3. **Standard Library**: Thư viện chuẩn của Python (`os`, `re`, `collections`, `dataclasses`, `tempfile`...) có giải quyết được không?
4. **Native / Built-in Features**: OpenCV, Ultralytics YOLO (`imgsz`, `half`, `track`, `vid_stride`), Fast-Plate-OCR, hoặc Streamlit (`@st.cache_resource`, `cap.set(cv2.CAP_PROP_POS_FRAMES, ...)`) có sẵn tính năng native không? Dùng trực tiếp thay vì tự viết lại.
5. **Existing Dependencies**: Các gói đã có trong `plate_app/requirements.txt` có xử lý được không? Không cài thêm package nặng nếu không thật sự cần.
6. **Minimum Viable Code**: Viết code ngắn gọn, rõ ràng, ít diff nhất có thể, nhưng **không đánh đổi** tính đúng đắn, xử lý lỗi và dọn tài nguyên (`cap.release()`, `os.unlink(...)`).

**Quy tắc thực thi**:
- Không tạo wrapper/helper thừa cho logic chỉ dùng 1 lần.
- Không over-engineer (tránh class hierarchy phức tạp, config layer thừa, hoặc đa luồng phức tạp khi bottleneck nằm ở chỗ đơn giản hơn như UI rendering hay frame skipping).

---

## 3. Archify Guidelines (`tt-a1i/archify`)

Khi thiết kế, giải thích hoặc tái cấu trúc pipeline xử lý (đặc biệt luồng video/camera), ưu tiên trực quan hóa kiến trúc và luồng dữ liệu theo tư duy **Archify**:

- **Rõ luồng dữ liệu (Data-flow)**: Luôn chỉ rõ từng node, input/output, và điểm nghẽn (bottleneck) giữa các bước:
  - `Input (cv2.VideoCapture)` → `Frame Selection / Skip` → `Resize / Pre-scale` → `YOLO Inference` → `Box Merge & Crop` → `OCR (với cache/skip trùng)` → `Post-process VN Plate` → `UI Render (Streamlit)`.
- **Kiến trúc trực quan**: Khi tạo tài liệu kiến trúc hoặc giải thích hệ thống, có thể xuất sơ đồ tương tác (Archify HTML skill) hoặc sơ đồ luồng rõ ràng (Mermaid `flowchart` / `sequenceDiagram`) để dễ trace upstream/downstream giữa UI, Detector và OCR.
- **Đặt đúng ranh giới**: Tách biệt phần xử lý nhận diện/tối ưu (`plate_recognizer.py`) khỏi phần hiển thị/điều khiển (`app.py`).

---

## 4. Quy ước kiểm thử & chạy ứng dụng

- Chạy giao diện:
  ```bash
  streamlit run plate_app/app.py
  ```
- Sau khi sửa code, luôn kiểm tra:
  - Import & syntax (`python -m py_compile plate_app/app.py plate_app/plate_recognizer.py`).
  - Chạy test/benchmark nhanh trên pipeline `PlateRecognizer` nếu có thay đổi logic detect/OCR/video.
