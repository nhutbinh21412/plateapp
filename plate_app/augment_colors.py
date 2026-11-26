"""Tạo thêm dữ liệu biển VÀNG và biển XANH bằng cách tô lại màu vùng biển số trắng.

Nhãn YOLO giữ nguyên (cùng vị trí khung). Ảnh mới có hậu tố _yel / _blu.

Chạy (trong thư mục plate_app):
    python augment_colors.py --root "dataset/Vietnam license-plate.v1i.yolo26"

Chỉ nhân bản tập train (không đụng valid/test) để việc đánh giá không bị lệch.
Dùng xong có thể xoá các file *_yel.* và *_blu.* để trở lại dataset gốc.
"""
import argparse
import glob
import os

import cv2
import numpy as np

YELLOW_BG = np.array([40, 205, 250], np.float32)   # BGR: nền vàng, chữ đen
BLUE_BG = np.array([190, 100, 15], np.float32)     # BGR: nền xanh, chữ trắng


def tint(region: np.ndarray, mode: str) -> np.ndarray:
    g = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    lo, hi = np.percentile(g, 2), np.percentile(g, 98)
    g = np.clip((g - lo) / max(hi - lo, 1e-3), 0, 1)[..., None]  # nền ~1, chữ ~0
    if mode == "yellow":
        out = YELLOW_BG * g
    else:
        out = 255.0 * (1 - g) + BLUE_BG * g
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="thư mục chứa train/ valid/ test/")
    ap.add_argument("--modes", nargs="+", default=["yellow", "blue"],
                    choices=["yellow", "blue"])
    args = ap.parse_args()

    img_dir = os.path.join(args.root, "train", "images")
    lbl_dir = os.path.join(args.root, "train", "labels")
    files = [f for ext in ("jpg", "jpeg", "png")
             for f in glob.glob(os.path.join(img_dir, f"*.{ext}"))]
    files = [f for f in files if "_yel" not in f and "_blu" not in f]

    made = 0
    for path in files:
        stem, ext = os.path.splitext(os.path.basename(path))
        lbl_path = os.path.join(lbl_dir, stem + ".txt")
        if not os.path.exists(lbl_path):
            continue
        img = cv2.imread(path)
        if img is None:
            continue
        H, W = img.shape[:2]
        with open(lbl_path) as f:
            lines = [ln.split() for ln in f.read().strip().splitlines() if ln.strip()]
        for mode in args.modes:
            out = img.copy()
            for _, cx, cy, w, h, *_ in lines:
                cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
                x1, y1 = max(0, int(cx - w / 2)), max(0, int(cy - h / 2))
                x2, y2 = min(W, int(cx + w / 2)), min(H, int(cy + h / 2))
                if x2 - x1 < 8 or y2 - y1 < 8:
                    continue
                out[y1:y2, x1:x2] = tint(img[y1:y2, x1:x2], mode)
            suffix = "_yel" if mode == "yellow" else "_blu"
            cv2.imwrite(os.path.join(img_dir, stem + suffix + ext), out)
            with open(os.path.join(lbl_dir, stem + suffix + ".txt"), "w") as f:
                f.write(open(lbl_path).read())
            made += 1
    print(f"Đã tạo {made} ảnh mới trong {img_dir}")


if __name__ == "__main__":
    main()