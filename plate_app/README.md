# Nhận diện biển số xe Việt Nam

YOLOv8 (phát hiện biển) → OpenCV (tiền xử lý) → EasyOCR / Tesseract (đọc ký tự) → Streamlit (giao diện).

## Cấu trúc

```
plate_app/
├── dataset/              # giải nén Vietnam_license-plate_v1i_yolo26.zip vào đây
├── data.yaml             # cấu hình dataset (1 lớp: plate)
├── train.py              # huấn luyện YOLOv8
├── plate_recognizer.py   # pipeline: detect → crop → OCR → sửa lỗi theo định dạng biển VN
├── app.py                # giao diện Streamlit
└── requirements.txt
```

## Các bước chạy

```bash
pip install -r requirements.txt

# 1. Giải nén dataset vào thư mục dataset/ (train/ valid/ test/)
# 2. Huấn luyện (GPU: --device 0, nên dùng GPU hoặc Google Colab)
python train.py --epochs 50 --model yolov8n.pt

# 3. Chạy giao diện (tự dùng runs/plate/weights/best.pt)
streamlit run app.py
```

Dataset: 704 ảnh train / 200 valid / 101 test, 1 lớp `plate` (Roboflow, CC BY 4.0).

## Tính năng giao diện

- **Ảnh**: tải ảnh, hiển thị khung + biển số + bảng kết quả.
- **Video**: xử lý mỗi N khung hình, tổng hợp danh sách biển số xuất hiện.
- **Camera**: chụp ảnh (`st.camera_input`) hoặc webcam liên tục (chạy local).
- Thanh bên: đổi OCR engine, ngưỡng confidence, nạp weights `.pt` khác.

## Lưu ý

- Tesseract cần cài riêng (Windows: https://github.com/UB-Mannheim/tesseract/wiki, Ubuntu: `sudo apt install tesseract-ocr`).
- Biển 2 dòng (xe máy) được tự tách đôi theo tỉ lệ khung; biển 1 dòng đọc trực tiếp.
- Hậu xử lý sửa nhầm O/0, B/8, S/5... theo vị trí (mã tỉnh, seri, số thứ tự) và định dạng `51F-123.45`.
- Webcam liên tục dùng `cv2.VideoCapture`, chỉ hoạt động khi chạy Streamlit trên máy có camera.
