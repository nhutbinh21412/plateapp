"""Lõi nhận diện biển số: YOLOv8 (vị trí) -> OpenCV (tiền xử lý) -> OCR (ký tự)."""
import itertools
import os
import re
from dataclasses import dataclass, field

import cv2
import numpy as np

# ---------- Hậu xử lý theo cấu trúc biển số Việt Nam ----------
# Ví dụ: 51F-123.45 | 30A-1234 | 59X1-123.45 | 29B1-123.45
TO_DIGIT = {"O": "0", "Q": "0", "I": "1", "L": "1", "Z": "2",
            "S": "5", "G": "6", "B": "8", "A": "4", "T": "7"}
# Biển số VN không dùng các chữ I, J, O, Q, R, W làm seri.
SERIES_LETTERS = "ABCDEFGHKLMNPSTUVXYZ"
# số hay bị nhầm với chữ ở vị trí seri (A hay bị đọc thành 1 hoặc 4)
TO_LETTER = {"0": "D", "1": "A", "2": "Z", "4": "A", "5": "S", "6": "G",
             "7": "T", "8": "B"}
# chữ không hợp lệ -> chữ giống nó nhất trong bảng seri
BAD_LETTER = {"I": "A", "J": "A", "O": "D", "Q": "D", "R": "B", "W": "V"}
_DBG = itertools.count()
ALLOWLIST = "ABCDEFGHKLMNPRSTUVXYZ0123456789"
# Trọng số phiếu: ảnh xám/nhị phân đọc ổn định hơn; CLAHE và làm nét hay bóp méo
# chữ số (vd 5 -> 6) nên chỉ tính nửa phiếu.
VARIANT_WEIGHT = {"xám": 1.0, "nhị phân": 1.0, "clahe": 0.6, "làm nét": 0.6}
OCR_CHARS = ALLOWLIST + ".-"  # cho OCR đọc cả dấu để không bắt nó "bịa" ra chữ số


def clean_text(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def fix_plate(raw: str) -> str:
    """Sửa lỗi OCR hay gặp (O/0, B/8, ...) dựa vào vị trí ký tự."""
    s = clean_text(raw)
    if len(s) == 10:  # dư 1 ký tự do viền biển: thử bỏ đầu hoặc cuối
        for cand in (s[1:], s[:-1]):
            f = fix_plate(cand)
            if is_valid(f):
                return f
    if len(s) < 7 or len(s) > 9:
        return s
    chars = list(s)
    for i in range(2):                      # 2 ký tự đầu: mã tỉnh -> số
        chars[i] = TO_DIGIT.get(chars[i], chars[i])
    c = TO_LETTER.get(chars[2], chars[2])      # ký tự seri -> chữ
    chars[2] = BAD_LETTER.get(c, c)
    if len(chars) == 7:
        n_tail = 4
    elif len(chars) == 9:
        n_tail = 5
    else:  # 8 ký tự: chữ+5 số (51F12345) hoặc 2 chữ+4 số (29MD1234)
        c3 = chars[3]
        n_tail = 4 if (c3.isalpha() and c3 not in TO_DIGIT) else 5
    for i in range(len(chars) - n_tail, len(chars)):
        chars[i] = TO_DIGIT.get(chars[i], chars[i])
    return "".join(chars)


def _split(s: str):
    """Tách (tỉnh, seri, số) theo độ dài; None nếu không khớp."""
    L = f"[{SERIES_LETTERS}]"
    pats = {7: rf"(\d{{2}})({L})(\d{{4}})",
            8: rf"(\d{{2}})({L})(\d{{5}})|(\d{{2}})({L}{L})(\d{{4}})",
            9: rf"(\d{{2}})({L}[{SERIES_LETTERS}0-9])(\d{{5}})"}
    p = pats.get(len(s))
    m = re.fullmatch(p, s) if p else None
    if not m:
        return None
    g = [x for x in m.groups() if x is not None]
    return g[0], g[1], g[2]


def format_plate(s: str, top_line: str = "") -> str:
    """Định dạng hiển thị: 51F12345 -> 51F-123.45.
    top_line: nội dung dòng trên của biển 2 dòng (nếu đọc được). Chuỗi 8 ký tự có thể là
    'chữ + 5 số' (30E-676.30) hoặc 'chữ+số + 4 số' (63Y1-0200); dòng trên 4 ký tự
    cho biết là kiểu thứ hai."""
    if (len(s) == 8 and len(top_line) == 4 and s.startswith(top_line)
            and s[3].isdigit()):
        return f"{s[:4]}-{s[4:]}"
    parts = _split(s)
    if not parts:
        return s
    prov, series, num = parts
    num = f"{num[:3]}.{num[3:]}" if len(num) == 5 else num
    return f"{prov}{series}-{num}"


def is_valid(s: str) -> bool:
    return _split(s) is not None


# ---------- Tiền xử lý ảnh biển số (OpenCV) ----------
def is_blue_plate(crop: np.ndarray) -> bool:
    """Biển xanh (xe cơ quan): nền xanh, chữ trắng."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    blue = (hsv[..., 0] >= 85) & (hsv[..., 0] <= 130) & (hsv[..., 1] > 80)
    return float(blue.mean()) > 0.3


def make_variants(crop: np.ndarray):
    """Tạo nhiều phiên bản xử lý ảnh của cùng một biển để OCR rồi bỏ phiếu.
    Trả về (tỉ lệ w/h của ảnh gốc, [(tên, ảnh xám)])."""
    h, w = crop.shape[:2]
    ratio = w / max(h, 1)
    # chuẩn hoá cỡ: mỗi dòng chữ cao ~100px
    target_h = 220 if ratio < 2.0 else 100
    scale = target_h / max(h, 1)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    img = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=interp)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if is_blue_plate(crop):          # biển xanh: chữ trắng -> đảo thành chữ tối
        gray = 255 - gray
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if bw.mean() < 127:              # nền phải sáng, chữ tối
        bw = 255 - bw
    sharp = cv2.addWeighted(gray, 1.6, cv2.GaussianBlur(gray, (0, 0), 3), -0.6, 0)
    return ratio, [("xám", gray), ("clahe", clahe),
                   ("nhị phân", bw), ("làm nét", sharp)]


def split_lines(img: np.ndarray, two_lines: bool):
    """Tách biển 2 dòng (xe máy, tỉ lệ w/h ~1.3-1.6) thành 2 ảnh; biển 1 dòng giữ nguyên."""
    if two_lines:
        h = img.shape[0]
        return [img[: int(h * 0.52)], img[int(h * 0.48):]]
    return [img]


def combine_lines(texts):
    """Ghép các dòng OCR. Biển 2 dòng: dòng trên = mã tỉnh + seri (tối đa 4 ký tự),
    dòng dưới = 4-5 chữ số; ký tự dư (thường là viền biển) bị bỏ ở đầu dòng."""
    if len(texts) == 2:
        top = clean_text(texts[0])
        bottom = "".join(TO_DIGIT.get(c, c) for c in clean_text(texts[1]))
        bottom = re.sub(r"\D", "", bottom)
        if len(bottom) > 5:
            bottom = bottom[-5:]
        if len(top) > 4:
            top = top[-4:]
        return top + bottom
    s = clean_text(texts[0]) if texts else ""
    # Biển 1 dòng (ô tô) chỉ có 1 chữ seri. Nếu dài 9 ký tự và ký tự thứ 4 giống
    # nét đứng (1/I/L) thì đó là dấu gạch ngang '-' bị đọc nhầm -> bỏ đi.
    if len(s) == 9 and s[3] in "1IL":
        s = s[:3] + s[4:]
    return s


def trim_edges(img: np.ndarray, ratio: float = 0.03) -> np.ndarray:
    """Cắt bớt mép trái/phải để loại viền biển bị đọc nhầm thành ký tự."""
    w = img.shape[1]
    return img[:, int(w * ratio): int(w * (1 - ratio))]


# ---------- OCR ----------
class OCREngine:
    def __init__(self, engine: str = "fastplate", gpu: bool = False):
        self.engine = engine
        self.last_top_line = ""   # dòng trên của biển 2 dòng (chỉ fastplate)
        if engine == "fastplate":
            # OCR chuyên cho biển số (ONNX, nhẹ). Model tự tải về lần chạy đầu.
            from fast_plate_ocr import LicensePlateRecognizer
            self.fp = LicensePlateRecognizer("cct-s-v2-global-model")
        elif engine == "easyocr":
            import easyocr
            self.reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)
        else:
            import pytesseract  # cần cài thêm Tesseract binary
            self.pt = pytesseract

    def read_line(self, img: np.ndarray):
        if self.engine == "easyocr":
            img = cv2.copyMakeBorder(img, 12, 12, 24, 24, cv2.BORDER_REPLICATE)
            if os.environ.get("PLATE_DEBUG"):
                os.makedirs("debug", exist_ok=True)
                cv2.imwrite(f"debug/line_{next(_DBG)}.png", img)
            res = self.reader.readtext(img, detail=1, paragraph=False,
                                       allowlist=OCR_CHARS)
            res.sort(key=lambda r: r[0][0][0])  # trái -> phải
            text = "".join(r[1] for r in res)
            conf = float(np.mean([r[2] for r in res])) if res else 0.0
            return text, conf
        cfg = f"--psm 7 -c tessedit_char_whitelist={OCR_CHARS}"
        data = self.pt.image_to_data(img, config=cfg,
                                     output_type=self.pt.Output.DICT)
        words = [(w, float(c)) for w, c in zip(data["text"], data["conf"])
                 if w.strip() and float(c) > 0]
        text = "".join(w for w, _ in words)
        conf = float(np.mean([c for _, c in words])) / 100 if words else 0.0
        return text, conf

    def _try(self, img: np.ndarray, two_lines: bool):
        texts, confs = [], []
        for line in split_lines(img, two_lines):
            t, c = self.read_line(trim_edges(line))
            texts.append(t)
            confs.append(c)
        raw = combine_lines(texts)
        return raw, fix_plate(raw), (float(np.mean(confs)) if confs else 0.0)

    def _read_fastplate(self, crop: np.ndarray):
        """Đọc cả biển (kể cả biển 2 dòng) trong một lần, không cần tách dòng."""
        def _run_fp(img_bgr):
            p = self.fp.run(img_bgr, return_confidence=True)[0]
            r = p.plate or ""
            c = clean_text(r)
            f = c if is_valid(c) else fix_plate(r)
            pr = p.char_probs[:len(r)] if p.char_probs is not None and r else None
            mc = float(np.mean(pr)) if pr is not None and len(pr) else 0.0
            mn = float(np.min(pr)) if pr is not None and len(pr) else 0.0
            return r, f, mc, mn

        raw, fixed, conf, min_c = _run_fp(crop)
        if not is_valid(fixed) or min_c < 0.70:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            clahe = cv2.cvtColor(
                cv2.createCLAHE(2.0, (4, 4)).apply(gray), cv2.COLOR_GRAY2BGR)
            r2, f2, c2, mn2 = _run_fp(clahe)
            if (is_valid(f2) and not is_valid(fixed)) or (
                is_valid(f2) == is_valid(fixed) and (mn2, c2) > (min_c, conf)
            ):
                raw, fixed, conf = r2, f2, c2
        self.last_top_line = ""
        h, w = crop.shape[:2]
        if len(fixed) == 8 and w / max(h, 1) < 2.0:
            # biển 2 dòng 8 ký tự: đọc riêng nửa trên để biết series dài 1 hay 2 ký tự
            top = self.fp.run(crop[: int(h * 0.55)])[0].plate or ""
            self.last_top_line = clean_text(top)
        details = [{"Ảnh": "gốc", "Kiểu": "fast-plate-ocr", "OCR thô": raw,
                    "Sau sửa": fixed, "Hợp lệ": "✅" if is_valid(fixed) else "⚠️",
                    "Tin cậy": f"{conf:.2f}"}]
        return raw, fixed, conf, details

    def read_plate(self, crop: np.ndarray):
        if self.engine == "fastplate":
            return self._read_fastplate(crop)
        ratio, variants = make_variants(crop)
        # Biển 2 dòng thường w/h < 2. Thử kiểu hợp lý trước; nếu chưa có kết quả
        # hợp lệ thì thử kiểu còn lại.
        order = [True, False] if ratio < 2.0 else [False, True]
        cands = []   # (tên ảnh, kiểu, raw, fixed, conf)
        for two in order:
            for name, v in variants:
                raw, fixed, conf = self._try(v, two)
                cands.append((name, "2 dòng" if two else "1 dòng", raw, fixed, conf))
            if any(is_valid(c[3]) for c in cands):
                break
        valid = [c for c in cands if is_valid(c[3])]
        pool = valid or cands
        votes = {}
        for name, _, raw, fixed, conf in pool:   # bỏ phiếu có trọng số
            v = votes.setdefault(fixed, [0.0, 0.0, raw, 0])
            v[0] += VARIANT_WEIGHT.get(name, 1.0)
            v[1] += conf
            v[3] += 1
        fixed, (score, tot, raw, cnt) = max(
            votes.items(), key=lambda kv: (kv[1][0], kv[1][1]))
        details = [{"Ảnh": n, "Kiểu": m, "OCR thô": r, "Sau sửa": f,
                    "Hợp lệ": "✅" if is_valid(f) else "⚠️", "Tin cậy": f"{c:.2f}"}
                   for n, m, r, f, c in cands]
        return raw, fixed, tot / cnt, details


def merge_boxes(boxes, gap_ratio: float = 0.05, v_overlap: float = 0.7):
    """Gộp các khung kề nhau / chồng nhau cùng hàng (YOLO đôi khi tách 1 biển thành nhiều mảnh).
    boxes: list (x1, y1, x2, y2, conf)."""
    boxes = list(boxes)
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                hgap = max(a[0], b[0]) - min(a[2], b[2])
                vover = min(a[3], b[3]) - max(a[1], b[1])
                hmin = min(a[3] - a[1], b[3] - b[1])
                wmax = max(a[2] - a[0], b[2] - b[0])
                if hgap <= gap_ratio * wmax and vover >= v_overlap * hmin:
                    boxes[i] = (min(a[0], b[0]), min(a[1], b[1]),
                                max(a[2], b[2]), max(a[3], b[3]), max(a[4], b[4]))
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return boxes


# ---------- Pipeline ----------
@dataclass
class PlateResult:
    box: tuple          # x1, y1, x2, y2
    det_conf: float
    raw: str            # chuỗi OCR thô
    text: str           # đã sửa lỗi + định dạng
    ocr_conf: float
    valid: bool         # khớp cấu trúc biển số VN
    candidates: list = field(default_factory=list)  # chi tiết từng lần đọc


class PlateRecognizer:
    def __init__(self, weights: str, ocr_engine: str = "fastplate", device=None,
                 vehicle_weights: str | None = None):
        import torch
        from ultralytics import YOLO

        use_cuda = torch.cuda.is_available() if device is None else str(device) != "cpu"
        self.device = device if device is not None else (0 if use_cuda else "cpu")
        self.half = bool(use_cuda and torch.cuda.is_available())
        self.det = YOLO(weights)
        self.veh_det = YOLO(vehicle_weights) if vehicle_weights else None
        self.ocr = OCREngine(ocr_engine, gpu=self.half)

    def _detect_boxes(self, frame_bgr: np.ndarray, conf: float, imgsz: int):
        raw_boxes = []
        if self.veh_det is not None:
            vr = self.veh_det.predict(
                frame_bgr, conf=0.3, imgsz=imgsz, half=self.half,
                classes=[2, 3, 5, 7], verbose=False, device=self.device)[0]
            crops = []
            for bx in vr.boxes:
                vx1, vy1, vx2, vy2 = map(int, bx.xyxy[0].tolist())
                if vx2 - vx1 >= 40 and vy2 - vy1 >= 40:
                    crops.append((vx1, vy1, frame_bgr[vy1:vy2, vx1:vx2]))
            if crops:
                prs = self.det.predict(
                    [c for _, _, c in crops], conf=conf, imgsz=640,
                    half=self.half, verbose=False, device=self.device)
                for (vx1, vy1, _), pr in zip(crops, prs):
                    for bx in pr.boxes:
                        px1, py1, px2, py2 = map(int, bx.xyxy[0].tolist())
                        raw_boxes.append((vx1 + px1, vy1 + py1,
                                          vx1 + px2, vy1 + py2, float(bx.conf[0])))
        if not raw_boxes:
            r = self.det.predict(frame_bgr, conf=conf, imgsz=imgsz, half=self.half,
                                 verbose=False, device=self.device)[0]
            raw_boxes = [(*map(int, bx.xyxy[0].tolist()), float(bx.conf[0]))
                         for bx in r.boxes]
        return raw_boxes

    def __call__(self, frame_bgr: np.ndarray, conf: float = 0.4, pad: float = 0.05,
                 imgsz: int = 640):
        H, W = frame_bgr.shape[:2]
        out = []
        raw_boxes = self._detect_boxes(frame_bgr, conf, imgsz)
        for x1, y1, x2, y2, dconf in merge_boxes(raw_boxes):
            px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
            crop = frame_bgr[max(0, y1 - py):min(H, y2 + py),
                             max(0, x1 - px):min(W, x2 + px)]
            if crop.size == 0:
                continue
            raw, fixed, oc, details = self.ocr.read_plate(crop)
            out.append(PlateResult((x1, y1, x2, y2), dconf, raw,
                                   format_plate(fixed, self.ocr.last_top_line), oc,
                                   is_valid(fixed), details))
        return out


def draw_results(frame: np.ndarray, results) -> np.ndarray:
    img = frame.copy()
    for r in results:
        x1, y1, x2, y2 = r.box
        color = (0, 160, 0) if r.valid else (0, 140, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = r.text or "?"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(img, (x1, max(0, y1 - th - 10)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(img, label, (x1 + 3, max(th, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img