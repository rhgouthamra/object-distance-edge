"""Monocular distance estimation from the pinhole camera model.

Two independent geometric estimates are provided:

1. Known-size (similar triangles), used for every class:

       h_px / f_y = H / Z            =>   Z = f_y * H / h_px

   where H is the real object height (m), h_px the box height (pixels) and
   f_y the focal length in pixels. Z is the depth along the optical axis.

2. Ground-plane contact, a cross-check for objects standing on the road
   (cones, barriers). With the camera at height h_cam and pitch theta, the ray
   through the bottom edge of the box at image row v hits the ground at

       Z = h_cam / tan(theta + atan((v - c_y) / f_y))

Lateral offset uses the box centre column u:  X = (u - c_x) * Z / f_x,
and the reported distance to the robot is the ground range sqrt(X^2 + Z^2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Camera:
    """Pinhole intrinsics for one image resolution, plus mounting geometry."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    height_m: float = 1.3
    pitch_rad: float = 0.0

    @classmethod
    def from_config(cls, cfg: dict, image_width: int, image_height: int) -> "Camera":
        """Build intrinsics for an image of the given size.

        f_px(native) = focal_length_mm / pixel_size_mm, then scaled by
        image_width / native_width (square pixels assumed).
        """
        f_native = cfg["focal_length_mm"] / (cfg["pixel_size_um"] / 1000.0)
        scale = image_width / cfg["native_width"]
        f = f_native * scale
        return cls(
            fx=f,
            fy=f,
            cx=cfg.get("cx_frac", 0.5) * image_width,
            cy=cfg.get("cy_frac", 0.5) * image_height,
            width=image_width,
            height=image_height,
            height_m=float(cfg.get("camera_height_m", 1.3)),
            pitch_rad=math.radians(float(cfg.get("pitch_deg", 0.0))),
        )

    @property
    def hfov_deg(self) -> float:
        return math.degrees(2 * math.atan(self.width / (2 * self.fx)))


@dataclass(frozen=True)
class DistanceEstimate:
    range_m: float            # ground distance camera -> object, sqrt(X^2 + Z^2)
    depth_m: float            # Z, along the optical axis (known-size method)
    lateral_m: float          # X, positive = right of the camera axis
    ground_depth_m: float | None  # Z from the ground-plane method, None if not valid


def depth_from_height(cam: Camera, box_height_px: float, real_height_m: float) -> float:
    """Z = f_y * H / h_px."""
    if box_height_px <= 0:
        raise ValueError("box height must be positive")
    return cam.fy * real_height_m / box_height_px


def depth_from_ground_contact(cam: Camera, v_bottom: float, min_angle_rad: float = 1e-3) -> float | None:
    """Depth of the point where the box bottom touches a flat road.

    Returns None when the bottom edge is at or above the horizon (ray never hits
    the ground), or when the box is cut off by the bottom of the image.
    """
    if v_bottom >= cam.height - 2:  # truncated by the image border: contact point not visible
        return None
    angle = cam.pitch_rad + math.atan((v_bottom - cam.cy) / cam.fy)
    if angle <= min_angle_rad:
        return None
    return cam.height_m / math.tan(angle)


def estimate_distance(
    cam: Camera,
    box_xyxy: tuple[float, float, float, float],
    real_height_m: float,
    on_ground: bool = True,
) -> DistanceEstimate:
    x1, y1, x2, y2 = box_xyxy
    z = depth_from_height(cam, y2 - y1, real_height_m)
    u = 0.5 * (x1 + x2)
    x = (u - cam.cx) * z / cam.fx
    zg = depth_from_ground_contact(cam, y2) if on_ground else None
    return DistanceEstimate(range_m=math.hypot(x, z), depth_m=z, lateral_m=x, ground_depth_m=zg)


def depth_from_disparity(focal_px: float, baseline_m: float, disparity_px: float) -> float:
    """Rectified stereo: Z = f * B / d  (see docs/stereo_disparity.md)."""
    if disparity_px <= 0:
        raise ValueError("disparity must be positive")
    return focal_px * baseline_m / disparity_px
