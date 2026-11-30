"""Create the edge-optimised variants of the fine-tuned model.

  models/yolov8n_nav.onnx         ONNX FP32 (baseline for ONNX Runtime)
  models/yolov8n_nav_fp16.onnx    ONNX FP16 (GPU)
  models/yolov8n_nav_int8.onnx    ONNX INT8, static post-training quantization (CPU)
  models/yolov8n_nav_320.onnx     ONNX FP32 at 320x320 input (cheaper input)
  models/yolov8n_nav_prune{P}.pt  global L1 unstructured pruning of all conv weights

Example:
    python scripts/optimize.py --data D:/nav_data/navdet_yolo/data.yaml
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.nn.utils import prune
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def export_onnx(weights: Path, out: Path, imgsz: int, half: bool) -> None:
    model = YOLO(str(weights))
    path = Path(model.export(format="onnx", imgsz=imgsz, half=half, device=0 if half else "cpu",
                             simplify=True, opset=17, dynamic=False))
    if path.resolve() != out.resolve():
        shutil.move(path, out)
    print("wrote", out)


def letterbox(img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = round(h * s), round(w * s)
    canvas = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return x[None]


def quantize_int8(fp32: Path, out: Path, calib_images: list[Path], imgsz: int) -> None:
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                          QuantType, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process
    import onnx

    class Reader(CalibrationDataReader):
        def __init__(self, files, input_name):
            self.it = iter(files)
            self.input_name = input_name

        def get_next(self):
            p = next(self.it, None)
            return None if p is None else {self.input_name: letterbox(cv2.imread(str(p)), imgsz)}

    pre = out.with_name(out.stem + "_pre.onnx")
    quant_pre_process(str(fp32), str(pre))
    m = onnx.load(str(pre))
    input_name = m.graph.input[0].name
    # Keep the detection head (box decoding / DFL / concat, model.22) in float: quantizing the
    # coordinate regression there destroys box accuracy, while it is a small share of the compute.
    exclude = [n.name for n in m.graph.node if "/model.22/" in n.name]
    quantize_static(str(pre), str(out), Reader(calib_images, input_name),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=exclude)
    pre.unlink(missing_ok=True)
    print(f"wrote {out}  ({len(exclude)} head nodes kept in float)")


def prune_model(weights: Path, out: Path, amount: float) -> float:
    """Global L1 unstructured pruning over every Conv2d weight; returns achieved sparsity."""
    model = YOLO(str(weights))
    convs = [(m, "weight") for m in model.model.modules() if isinstance(m, torch.nn.Conv2d)]
    prune.global_unstructured(convs, pruning_method=prune.L1Unstructured, amount=amount)
    for m, name in convs:
        prune.remove(m, name)  # make the zeros permanent
    total = sum(m.weight.numel() for m, _ in convs)
    zeros = sum((m.weight == 0).sum().item() for m, _ in convs)
    model.save(str(out))
    print(f"wrote {out}  conv sparsity {zeros / total:.1%}")
    return zeros / total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", default=str(MODELS / "yolov8n_nav.pt"))
    ap.add_argument("--calib", type=int, default=300, help="calibration images for INT8")
    ap.add_argument("--prune", type=float, nargs="*", default=[0.1, 0.3, 0.5])
    ap.add_argument("--skip-export", action="store_true", help="reuse existing ONNX exports")
    args = ap.parse_args()

    w = Path(args.weights)
    if not args.skip_export:
        # Ultralytics always writes <weights>.onnx, so the plain FP32 export goes last
        export_onnx(w, MODELS / "yolov8n_nav_fp16.onnx", 640, half=True)
        export_onnx(w, MODELS / "yolov8n_nav_320.onnx", 320, half=False)
        export_onnx(w, MODELS / "yolov8n_nav.onnx", 640, half=False)

    with open(args.data, "r", encoding="utf-8") as f:
        d = yaml.safe_load(f)
    files = sorted((Path(d["path"]) / "images" / "train").glob("*.jpg"))  # 'train' may be a txt list
    random.Random(0).shuffle(files)
    quantize_int8(MODELS / "yolov8n_nav.onnx", MODELS / "yolov8n_nav_int8.onnx", files[: args.calib], 640)

    for p in args.prune:
        prune_model(w, MODELS / f"yolov8n_nav_prune{int(p * 100)}.pt", p)


if __name__ == "__main__":
    main()
