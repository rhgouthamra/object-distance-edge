"""Run detection + distance on images, a folder, or a video and save annotated output.

Each box is labelled like "Cone, 1.5m". Works with .pt, .onnx and .engine weights.

Examples:
    python scripts/infer.py --source samples/ --weights models/yolov8n_nav.pt
    python scripts/infer.py --source road.mp4 --weights models/yolov8n_nav_fp16.onnx --device 0
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from navdet.detector import Detector  # noqa: E402
from navdet.pipeline import NavPerception  # noqa: E402

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--weights", default=str(ROOT / "models" / "yolov8n_nav.pt"))
    ap.add_argument("--out", default=str(ROOT / "results" / "annotated"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    nav = NavPerception(Detector(args.weights, imgsz=args.imgsz, conf=args.conf, device=args.device))
    src = Path(args.source)

    rows = []
    if src.suffix.lower() in VIDEO_EXT:
        cap = cv2.VideoCapture(str(src))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(out / f"{src.stem}_annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            img, res = nav.annotate(frame)
            writer.write(img)
            rows += [(f"{src.name}:{i}", r.label, r.detection.confidence, r.distance.range_m) for r in res]
            i += 1
        writer.release()
    else:
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXT) if src.is_dir() else [src]
        for p in files:
            img, res = nav.annotate(cv2.imread(str(p)))
            cv2.imwrite(str(out / p.name), img)
            rows += [(p.name, r.label, r.detection.confidence, r.distance.range_m) for r in res]
            print(p.name, ", ".join(f"{r.label} {r.distance.range_m:.1f}m" for r in res))

    with open(out / "detections.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "class", "confidence", "distance_m"])
        w.writerows((a, b, f"{c:.3f}", f"{d:.2f}") for a, b, c, d in rows)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
