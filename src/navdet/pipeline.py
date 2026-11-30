"""Detection + distance in one call: image in, list of labelled objects out."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .annotate import draw
from .config import ClassInfo, load_camera_config, load_classes
from .detector import Detection, Detector
from .distance import Camera, DistanceEstimate, estimate_distance

# Classes whose bottom edge touches the road (ground-plane cross-check is valid).
GROUND_CLASSES = {"cone", "barrier"}


@dataclass(frozen=True)
class NavResult:
    detection: Detection
    label: str
    distance: DistanceEstimate


class NavPerception:
    def __init__(self, detector: Detector, camera_cfg: dict | None = None,
                 classes: dict[int, ClassInfo] | None = None):
        self.detector = detector
        self.camera_cfg = camera_cfg or load_camera_config()
        self.classes = classes or load_classes()
        self._cam_cache: dict[tuple[int, int], Camera] = {}

    def camera_for(self, width: int, height: int) -> Camera:
        key = (width, height)
        if key not in self._cam_cache:
            self._cam_cache[key] = Camera.from_config(self.camera_cfg, width, height)
        return self._cam_cache[key]

    def __call__(self, image_bgr: np.ndarray) -> list[NavResult]:
        h, w = image_bgr.shape[:2]
        cam = self.camera_for(w, h)
        out = []
        for det in self.detector(image_bgr):
            info = self.classes.get(det.class_id)
            if info is None:
                continue
            dist = estimate_distance(cam, det.xyxy, info.real_height_m,
                                     on_ground=info.name in GROUND_CLASSES)
            out.append(NavResult(det, info.label, dist))
        return out

    def annotate(self, image_bgr: np.ndarray) -> tuple[np.ndarray, list[NavResult]]:
        results = self(image_bgr)
        return draw(image_bgr, results), results
