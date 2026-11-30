"""Extra credit: warp a road image to a bird's-eye view and plot detections on it.

Each object is placed at its (X, Z) from the distance module, so the BEV doubles
as a visual check that the homography and the distance estimates agree.

Example:
    python scripts/birds_eye_view.py --image samples/bdd_example.jpg --pitch 2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from navdet.annotate import COLOURS  # noqa: E402
from navdet.bev import BirdsEye  # noqa: E402
from navdet.config import load_camera_config  # noqa: E402
from navdet.detector import Detector  # noqa: E402
from navdet.pipeline import NavPerception  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--weights", default=str(ROOT / "models" / "yolov8n_nav.pt"))
    ap.add_argument("--pitch", type=float, default=None, help="override camera pitch (deg, + = down)")
    ap.add_argument("--cam-height", type=float, default=None, help="override camera height (m)")
    ap.add_argument("--out", default=str(ROOT / "results" / "bev"))
    args = ap.parse_args()

    cfg = load_camera_config()
    if args.pitch is not None:
        cfg["pitch_deg"] = args.pitch
    if args.cam_height is not None:
        cfg["camera_height_m"] = args.cam_height

    img = cv2.imread(args.image)
    nav = NavPerception(Detector(args.weights), camera_cfg=cfg)
    annotated, results = nav.annotate(img)
    cam = nav.camera_for(img.shape[1], img.shape[0])

    bev = BirdsEye(cam, x_range=10, z_min=2, z_max=40, px_per_m=15)
    top = bev.draw_grid(bev.warp(img))
    for r in results:
        X, Z = r.distance.lateral_m, r.distance.depth_m
        if bev.z_min <= Z <= bev.z_max and abs(X) <= bev.x_range:
            p = bev.ground_to_bev(X, Z)
            cv2.circle(top, p, 6, COLOURS.get(r.detection.class_id, (0, 255, 0)), -1)
            cv2.putText(top, f"{r.label} {r.distance.range_m:.1f}m", (p[0] + 8, p[1] + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

    # side by side, BEV scaled to the image height
    s = annotated.shape[0] / top.shape[0]
    top = cv2.resize(top, (int(top.shape[1] * s), annotated.shape[0]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{Path(args.image).stem}_bev.jpg"
    cv2.imwrite(str(path), np.hstack([annotated, top]))
    print("saved", path)


if __name__ == "__main__":
    main()
