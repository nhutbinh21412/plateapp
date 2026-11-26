"""Giao diện Streamlit nhận diện biển số xe.

Chạy:  streamlit run app.py
"""
import difflib
import os
import tempfile

import cv2
import numpy as np
import streamlit as st

from plate_recognizer import PlateRecognizer, draw_results

DEFAULT_WEIGHTS = "runs/plate/weights/best.pt"
VEHICLE_WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolov8n.pt")

st.set_page_config(page_title="Nhận diện biển số xe", page_icon="🚘", layout="wide")
st.title("Nhận diện biển số xe Việt Nam")
st.caption("YOLOv8 (phát hiện) + OpenCV (tiền xử lý) + OCR (đọc ký tự)")


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Cấu hình")
    weights_file = st.file_uploader("Weights YOLO tuỳ chọn (.pt)", type=["pt"])
    ocr_engine = st.selectbox("OCR engine", ["fastplate", "easyocr"])
    conf = st.slider("Ngưỡng phát hiện (confidence)", 0.1, 0.9, 0.4, 0.05)
    imgsz = st.select_slider("Kích thước ảnh YOLO (imgsz)", [640, 960, 1280], value=640)
    two_stage = st.checkbox("Phát hiện 2 tầng (bắt xe ở xa)",
                            value=os.path.exists(VEHICLE_WEIGHTS))
    frame_skip = st.slider("Video: xử lý mỗi N khung hình", 1, 15, 5)


@st.cache_resource(show_spinner="Đang tải mô hình...")
def load_recognizer(weights_path: str, engine: str, veh_weights: str | None):
    return PlateRecognizer(weights_path, ocr_engine=engine, vehicle_weights=veh_weights)


def resolve_weights():
    if weights_file is not None:
        tmp = os.path.join(tempfile.gettempdir(), weights_file.name)
        with open(tmp, "wb") as f:
            f.write(weights_file.getbuffer())
        return tmp
    return DEFAULT_WEIGHTS if os.path.exists(DEFAULT_WEIGHTS) else None


weights_path = resolve_weights()
if weights_path is None:
    st.error(f"Chưa có weights. Hãy chạy `python train.py` (tạo `{DEFAULT_WEIGHTS}`) "
             "hoặc tải file .pt ở thanh bên.")
    st.stop()

veh_weights = VEHICLE_WEIGHTS if (two_stage and os.path.exists(VEHICLE_WEIGHTS)) else None
recognizer = load_recognizer(weights_path, ocr_engine, veh_weights)


def show_table(results):
    if not results:
        st.warning("Không phát hiện biển số nào.")
        return
    st.table([{
        "Biển số": r.text or "(không đọc được)",
        "Hợp lệ": "✅" if r.valid else "⚠️",
        "Độ tin cậy YOLO": f"{r.det_conf:.2f}",
        "Độ tin cậy OCR": f"{r.ocr_conf:.2f}",
        "OCR thô": r.raw,
    } for r in results])
    for r in results:
        with st.expander(f"Chi tiết các lần đọc: {r.text}"):
            st.table(r.candidates)


def _dedup_plates(seen: dict) -> list:
    """Gộp các biến thể đọc nhầm 1-2 ký tự vào biển số xuất hiện nhiều/tin cậy nhất."""
    items = sorted(seen.items(), key=lambda x: (-x[1][0], -x[1][1]))
    kept = []
    for text, (cnt, conf_val) in items:
        merged = False
        for k_text, k_stats in kept:
            if (cnt <= 2 and k_stats[0] > cnt
                    and difflib.SequenceMatcher(None, text, k_text).ratio() >= 0.75):
                k_stats[0] += cnt
                merged = True
                break
        if not merged:
            kept.append([text, [cnt, conf_val]])
    return kept


def _to_preview_rgb(bgr: np.ndarray, max_w: int = 960) -> np.ndarray:
    """Thu nhỏ khung hình hiển thị (nếu quá rộng) để giảm tải render Streamlit."""
    h, w = bgr.shape[:2]
    if w > max_w:
        bgr = cv2.resize(bgr, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def process_image(bgr):
    results = recognizer(bgr, conf=conf, imgsz=imgsz)
    annotated = draw_results(bgr, results)
    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
    show_table(results)


tab_img, tab_vid, tab_cam = st.tabs(["🖼️ Ảnh", "🎞️ Video", "📷 Camera"])

# ---------------- Ảnh ----------------
with tab_img:
    up = st.file_uploader("Tải ảnh", type=["jpg", "jpeg", "png", "bmp", "webp"], key="img")
    if up:
        bgr = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
        process_image(bgr)

# ---------------- Video ----------------
with tab_vid:
    upv = st.file_uploader("Tải video", type=["mp4", "avi", "mov", "mkv"], key="vid")
    if upv and st.button("Bắt đầu xử lý video"):
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(upv.read())
        tmp.close()
        cap = cv2.VideoCapture(tmp.name)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        holder, bar = st.empty(), st.progress(0.0)
        seen = {}  # biển số hợp lệ -> [số lần thấy, độ tin cậy OCR cao nhất]
        i, processed = 0, 0
        try:
            while cap.isOpened():
                if i % frame_skip != 0:
                    if not cap.grab():
                        break
                    i += 1
                    continue
                ok, frame = cap.read()
                if not ok:
                    break
                results = recognizer(frame, conf=conf, imgsz=imgsz)
                for r in results:
                    if r.valid and r.text:
                        cnt, best = seen.get(r.text, [0, 0.0])
                        seen[r.text] = [cnt + 1, max(best, r.ocr_conf)]
                holder.image(_to_preview_rgb(draw_results(frame, results)),
                             use_container_width=True)
                processed += 1
                i += 1
                bar.progress(min(i / total, 1.0))
            bar.progress(1.0)
        finally:
            cap.release()
            os.unlink(tmp.name)
        st.success(f"Xong {i} khung hình (đã nhận diện {processed} khung).")
        if seen:
            st.subheader("Các biển số đã phát hiện")
            st.table([{"Biển số": k, "Số lần thấy": cnt, "Độ tin cậy OCR": f"{v:.2f}"}
                      for k, (cnt, v) in _dedup_plates(seen)])
        else:
            st.warning("Không phát hiện biển số hợp lệ nào trong video.")

# ---------------- Camera ----------------
with tab_cam:
    mode = st.radio("Chế độ", ["Chụp ảnh", "Webcam liên tục (chạy local)"], horizontal=True)
    if mode == "Chụp ảnh":
        shot = st.camera_input("Chụp ảnh biển số")
        if shot:
            bgr = cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            process_image(bgr)
    else:
        cam_id = st.number_input("Chỉ số camera", 0, 10, 0)
        run = st.toggle("Bật webcam")
        holder, info = st.empty(), st.empty()
        if run:
            cap = cv2.VideoCapture(int(cam_id))
            if not cap.isOpened():
                st.error("Không mở được camera.")
            i = 0
            try:
                while run and cap.isOpened():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if i % frame_skip == 0:
                        res = recognizer(frame, conf=conf, imgsz=imgsz)
                        texts = [r.text for r in res if r.text]
                        info.markdown("**Biển số:** " + (", ".join(texts) or "—"))
                        holder.image(_to_preview_rgb(draw_results(frame, res)),
                                     use_container_width=True)
                    i += 1
            finally:
                cap.release()
