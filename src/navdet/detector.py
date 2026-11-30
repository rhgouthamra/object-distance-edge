"""Thin wrapper over an Ultralytics YOLO model (.pt, .onnx or .engine)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Detection:
    class_id: int
    confidence: float
    xyxy: tuple[float, float, float, float]  # pixels in the input image


class Detector:
    def __init__(self, weights: str, imgsz: int = 640, conf: float = 0.35, iou: float = 0.5,
                 device: str | int | None = None, half: bool = False):
        from ultralytics import YOLO  # imported lazily so the geometry code has no heavy deps

        self.model = YOLO(weights, task="detect")
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = device
        self.half = half

    def __call__(self, image_bgr: np.ndarray) -> list[Detection]:
        res = self.model.predict(image_bgr, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                                 device=self.device, half=self.half, verbose=False)[0]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        conf = boxes.conf.cpu().numpy()
        return [Detection(int(c), float(p), tuple(map(float, b))) for b, c, p in zip(xyxy, cls, conf)]
