"""Transfer learning: fine-tune a COCO-pretrained YOLOv8n on cone / barrier / stop_sign.

Example:
    python scripts/train.py --data D:/nav_data/navdet_yolo/data.yaml --epochs 20
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="data.yaml written by prepare_data.py")
    ap.add_argument("--weights", default="yolov8n.pt", help="COCO-pretrained starting point")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=640)
    # 16 runs out of memory on a 4 GB GTX 1650: images with 30+ cones/panels blow up the label assigner
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--name", default="yolov8n_nav")
    args = ap.parse_args()

    model = YOLO(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(ROOT / "runs"),
        name=args.name,
        exist_ok=True,
        pretrained=True,
        cos_lr=True,
        close_mosaic=3,
        patience=50,
        seed=0,
        plots=True,
    )
    best = ROOT / "runs" / args.name / "weights" / "best.pt"
    (ROOT / "models").mkdir(exist_ok=True)
    shutil.copy2(best, ROOT / "models" / "yolov8n_nav.pt")
    print(f"best weights copied to {ROOT / 'models' / 'yolov8n_nav.pt'}")


if __name__ == "__main__":
    main()
