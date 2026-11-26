"""Huấn luyện YOLOv8 phát hiện biển số xe.

Chạy:  python train.py --epochs 50 --device 0 --workers 2
Kết quả: runs/plate/weights/best.pt
"""
import argparse
import os

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data.yaml")
    ap.add_argument("--model", default="yolov8n.pt", help="yolov8n/s/m.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="0 cho GPU, cpu cho CPU")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=os.path.abspath("runs"),
        name="plate",
        exist_ok=True,
        patience=15,
    )
    metrics = model.val(data=args.data, split="test", workers=args.workers)
    print(f"mAP50 = {metrics.box.map50:.3f} | mAP50-95 = {metrics.box.map:.3f}")


if __name__ == "__main__":
    main()