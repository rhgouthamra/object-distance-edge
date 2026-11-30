"""Measure the real focal length of your robot camera with a printed checkerboard.

Take 15-20 photos of a checkerboard from different angles, then run:
    python scripts/calibrate_camera.py --images calib/ --cols 9 --rows 6 --square-mm 25

It prints fx, fy, cx, cy (pixels) for the photo resolution and the focal length in mm
for a given pixel size. Put the result into configs/camera.yaml.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--cols", type=int, default=9, help="inner corners per row")
    ap.add_argument("--rows", type=int, default=6, help="inner corners per column")
    ap.add_argument("--square-mm", type=float, default=25.0)
    ap.add_argument("--pixel-size-um", type=float, default=None, help="sensor pixel size, to report f in mm")
    args = ap.parse_args()

    objp = np.zeros((args.rows * args.cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square_mm
    obj_pts, img_pts, size = [], [], None
    for p in sorted(Path(args.images).glob("*.*")):
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, (args.cols, args.rows))
        if not ok:
            print("no board:", p.name)
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                   (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
        obj_pts.append(objp)
        img_pts.append(corners)
    if len(obj_pts) < 5:
        raise SystemExit("need at least 5 images with a detected board")

    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    print(f"images used: {len(obj_pts)}   reprojection RMS: {rms:.3f} px   resolution: {size[0]}x{size[1]}")
    print(f"fx={K[0, 0]:.1f}  fy={K[1, 1]:.1f}  cx={K[0, 2]:.1f}  cy={K[1, 2]:.1f}")
    print("distortion:", np.round(dist.ravel(), 4))
    if args.pixel_size_um:
        print(f"focal length = fx * pixel size = {K[0, 0] * args.pixel_size_um / 1000:.3f} mm")


if __name__ == "__main__":
    main()
