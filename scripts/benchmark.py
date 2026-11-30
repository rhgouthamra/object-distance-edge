"""Accuracy (mAP on the validation split) and speed (CPU vs GPU) for every model variant.

Speed protocol: N validation images are loaded into memory first, the first
--warmup frames are run and discarded, then the per-frame time is measured
end to end (pre-processing + inference + NMS) at batch size 1. FPS = 1000 / mean ms.

Example:
    python scripts/benchmark.py --data D:/nav_data/navdet_yolo/data.yaml
"""

from __future__ import annotations

import argparse
import csv
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "models"

# (name, weights, imgsz, device, half, what it shows)
VARIANTS = [
    ("PyTorch FP32", M / "yolov8n_nav.pt", 640, "cpu", False),
    ("PyTorch FP32", M / "yolov8n_nav.pt", 640, "0", False),
    ("PyTorch FP16", M / "yolov8n_nav.pt", 640, "0", True),
    ("ONNX FP32", M / "yolov8n_nav.onnx", 640, "cpu", False),
    ("ONNX FP32", M / "yolov8n_nav.onnx", 640, "0", False),
    ("ONNX FP16", M / "yolov8n_nav_fp16.onnx", 640, "0", True),
    ("ONNX INT8 (static PTQ)", M / "yolov8n_nav_int8.onnx", 640, "cpu", False),
    ("ONNX FP32 @320", M / "yolov8n_nav_320.onnx", 320, "cpu", False),
    ("ONNX FP32 @320", M / "yolov8n_nav_320.onnx", 320, "0", False),
    ("Pruned 10% (L1)", M / "yolov8n_nav_prune10.pt", 640, "0", False),
    ("Pruned 30% (L1)", M / "yolov8n_nav_prune30.pt", 640, "0", False),
    ("Pruned 50% (L1)", M / "yolov8n_nav_prune50.pt", 640, "0", False),
    ("Pruned 30% (L1)", M / "yolov8n_nav_prune30.pt", 640, "cpu", False),
]


def speed(model: YOLO, frames: list[np.ndarray], imgsz: int, device: str, half: bool, warmup: int) -> dict:
    times = []
    for i, f in enumerate(frames):
        if device != "cpu":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.predict(f, imgsz=imgsz, device=device, half=half, conf=0.25, verbose=False)
        if device != "cpu":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1000)
    t = np.array(times)
    # FPS from the median: robust to the clock/power-management spikes seen on a laptop
    return {"mean_ms": t.mean(), "p50_ms": np.median(t), "p95_ms": np.percentile(t, 95),
            "fps": 1000 / np.median(t), "frames": len(t)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--out", default=str(ROOT / "results" / "benchmark.csv"))
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    with open(args.data, "r", encoding="utf-8") as f:
        d = yaml.safe_load(f)
    val_files = sorted((Path(d["path"]) / d["val"]).glob("*.jpg"))
    step = max(1, len(val_files) // args.frames)
    frames = [cv2.imread(str(p)) for p in val_files[::step][: args.frames]]

    rows = []
    done_map = {}
    for name, w, imgsz, device, half in VARIANTS:
        if not w.exists():
            print("skip (missing)", w.name)
            continue
        hw = "GPU" if device != "cpu" else "CPU"
        print(f"\n=== {name} | {hw} | {w.name}")
        model = YOLO(str(w), task="detect")
        key = (str(w), imgsz, half)
        if key not in done_map:  # accuracy does not depend on CPU vs GPU, measure once
            # INT8 QDQ ONNX only runs on the CPU provider; everything else is validated on the GPU
            vdev = "cpu" if (device == "cpu" and w.suffix == ".onnx") else "0"
            met = model.val(data=args.data, imgsz=imgsz, batch=1 if w.suffix == ".onnx" else 16,
                            device=vdev, half=half, plots=False, verbose=False)
            done_map[key] = {"mAP50": met.box.map50, "mAP50_95": met.box.map,
                             **{f"AP50_{n}": met.box.ap50[i] for i, n in enumerate(met.names.values())
                                if i < len(met.box.ap50)}}
        s = speed(model, frames, imgsz, device, half, args.warmup)
        row = {"variant": name, "hardware": hw, "file": w.name, "imgsz": imgsz,
               "size_MB": w.stat().st_size / 1e6, **done_map[key], **s}
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    md = [f"CPU: {platform.processor()} | GPU: {gpu} | frames timed: {rows[0]['frames'] if rows else 0} "
          f"(after {args.warmup} warm-up)\n",
          "| Variant | HW | Size (MB) | mAP50 | mAP50-95 | median ms | mean ms | p95 ms | FPS (median) |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['variant']} | {r['hardware']} | {r['size_MB']:.1f} | {r['mAP50']:.3f} | "
                  f"{r['mAP50_95']:.3f} | {r['p50_ms']:.1f} | {r['mean_ms']:.1f} | {r['p95_ms']:.1f} | "
                  f"{r['fps']:.1f} |")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
