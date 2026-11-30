"""Bird's-eye view (inverse perspective mapping) from the camera model.

A point on the flat road, at lateral X and forward Z (metres), lies at
P_w = (X, h, Z) in camera-aligned axes (x right, y down, z forward), with h the
camera height. Pitching the camera down by theta rotates it: P_c = R_x(theta) P_w.
Projecting with K gives a plane-to-image homography

    s [u, v, 1]^T = K [r1  r3  h*r2] [X, Z, 1]^T  =  H_ground [X, Z, 1]^T

(r_i = columns of R_x). The bird's-eye image is the inverse warp: each BEV pixel
-> (X, Z) on the road -> image pixel via H_ground.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .distance import Camera


def ground_to_image_homography(cam: Camera) -> np.ndarray:
    K = np.array([[cam.fx, 0, cam.cx], [0, cam.fy, cam.cy], [0, 0, 1]], dtype=np.float64)
    c, s = math.cos(cam.pitch_rad), math.sin(cam.pitch_rad)
    R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
    return K @ np.column_stack([R[:, 0], R[:, 2], cam.height_m * R[:, 1]])


class BirdsEye:
    """Maps the road region [-x_range, x_range] x [z_min, z_max] metres to a top-down image."""

    def __init__(self, cam: Camera, x_range: float = 10.0, z_min: float = 2.0, z_max: float = 40.0,
                 px_per_m: float = 15.0):
        self.cam = cam
        self.x_range, self.z_min, self.z_max, self.ppm = x_range, z_min, z_max, px_per_m
        self.size = (int(2 * x_range * px_per_m), int((z_max - z_min) * px_per_m))  # (w, h)
        # BEV pixel (bx, by) -> ground (X, Z):  X = bx/ppm - x_range,  Z = z_max - by/ppm
        bev_to_ground = np.array([[1 / px_per_m, 0, -x_range], [0, -1 / px_per_m, z_max], [0, 0, 1]])
        self.bev_to_image = ground_to_image_homography(cam) @ bev_to_ground

    def ground_to_bev(self, X: float, Z: float) -> tuple[int, int]:
        return int((X + self.x_range) * self.ppm), int((self.z_max - Z) * self.ppm)

    def warp(self, image: np.ndarray) -> np.ndarray:
        # bev_to_image maps destination -> source, hence WARP_INVERSE_MAP
        return cv2.warpPerspective(image, self.bev_to_image, self.size,
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def draw_grid(self, bev: np.ndarray, step_m: float = 5.0) -> np.ndarray:
        out = bev.copy()
        z = math.ceil(self.z_min / step_m) * step_m
        while z <= self.z_max:
            _, y = self.ground_to_bev(0, z)
            cv2.line(out, (0, y), (self.size[0], y), (200, 200, 200), 1)
            cv2.putText(out, f"{z:.0f}m", (3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            z += step_m
        cx, _ = self.ground_to_bev(0, 0)
        cv2.line(out, (cx, 0), (cx, self.size[1]), (200, 200, 200), 1)
        return out
