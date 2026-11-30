"""navdet: navigation object detection + monocular distance estimation for edge devices."""

from .config import ClassInfo, load_camera_config, load_classes
from .distance import Camera, DistanceEstimate, estimate_distance

__all__ = [
    "ClassInfo",
    "load_camera_config",
    "load_classes",
    "Camera",
    "DistanceEstimate",
    "estimate_distance",
]
