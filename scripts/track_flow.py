"""Extra credit: track cones across frames with sparse optical flow (pyramidal Lucas-Kanade).

The detector runs every --detect-every frames. In between, each box is moved by
the median displacement of corner features tracked inside it, so the (expensive)
network is skipped on most frames. A track ID is kept by IoU matching when the
detector runs again, and each box keeps a trail of its centre.

Example:
    python scripts/track_flow.py --source clip.mp4 --detect-every 5
    python scripts/track_flow.py --source frames_folder/ --detect-every 5
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from navdet.annotate import COLOURS, format_label  # noqa: E402
from navdet.data.common import iou  # noqa: E402
from navdet.detector import Detector  # noqa: E402
from navdet.pipeline import NavPerception  # noqa: E402
from navdet.distance import estimate_distance  # noqa: E402

LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def frames_from(source: Path):
    if source.is_dir():
        for p in sorted(source.glob("*.jpg")) + sorted(source.glob("*.png")):
            yield cv2.imread(str(p))
    else:
        cap = cv2.VideoCapture(str(source))
        while True:
            ok, f = cap.read()
            if not ok:
                return
            yield f


class Track:
    def __init__(self, tid, cls, box):
        self.id, self.cls, self.box = tid, cls, np.array(box, dtype=np.float32)
        self.trail = deque(maxlen=30)

    def centre(self):
        return int((self.box[0] + self.box[2]) / 2), int((self.box[1] + self.box[3]) / 2)


def flow_update(prev_gray, gray, tracks):
    for t in tracks:
        x1, y1, x2, y2 = t.box.astype(int)
        mask = np.zeros_like(prev_gray)
        mask[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = 255
        pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=30, qualityLevel=0.01, minDistance=3, mask=mask)
        if pts is None or len(pts) < 3:
            continue
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, **LK)
        good = st.ravel() == 1
        if good.sum() < 3:
            continue
        d = np.median((nxt[good] - pts[good]).reshape(-1, 2), axis=0)
        t.box += np.array([d[0], d[1], d[0], d[1]], dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--weights", default=str(ROOT / "models" / "yolov8n_nav.pt"))
    ap.add_argument("--detect-every", type=int, default=5)
    ap.add_argument("--classes", type=int, nargs="*", default=[0], help="class ids to track (0 = cone)")
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--out", default=str(ROOT / "results" / "tracking"))
    args = ap.parse_args()

    nav = NavPerception(Detector(args.weights))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer, prev_gray, tracks, next_id = None, None, [], 0

    for i, frame in enumerate(frames_from(Path(args.source))):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if i % args.detect_every == 0:
            dets = [r.detection for r in nav(frame) if r.detection.class_id in args.classes]
            new_tracks = []
            for d in dets:
                best = max(tracks, key=lambda t: iou(t.box, d.xyxy), default=None)
                if best is not None and iou(best.box, d.xyxy) > 0.3:
                    best.box = np.array(d.xyxy, dtype=np.float32)
                    tracks.remove(best)
                    new_tracks.append(best)
                else:
                    new_tracks.append(Track(next_id, d.class_id, d.xyxy))
                    next_id += 1
            tracks = new_tracks
        elif prev_gray is not None:
            flow_update(prev_gray, gray, tracks)

        cam = nav.camera_for(frame.shape[1], frame.shape[0])
        vis = frame.copy()
        for t in tracks:
            t.trail.append(t.centre())
            info = nav.classes[t.cls]
            dist = estimate_distance(cam, tuple(t.box), info.real_height_m)
            c = COLOURS.get(t.cls, (0, 255, 0))
            x1, y1, x2, y2 = t.box.astype(int)
            cv2.rectangle(vis, (x1, y1), (x2, y2), c, 2)
            cv2.putText(vis, f"#{t.id} {format_label(info.label, dist.range_m)}", (x1, max(12, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
            pts = np.array(t.trail, dtype=np.int32)
            if len(pts) > 1:
                cv2.polylines(vis, [pts], False, c, 2)
        tag = "DETECT" if i % args.detect_every == 0 else "FLOW"
        cv2.putText(vis, f"frame {i}  {tag}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if writer is None:
            h, w = vis.shape[:2]
            writer = cv2.VideoWriter(str(out_dir / "cone_tracking.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     args.fps, (w, h))
        writer.write(vis)
        if i % 10 == 9:  # snapshots, mostly on optical-flow frames
            cv2.imwrite(str(out_dir / f"frame_{i:03d}.jpg"), vis)
        prev_gray = gray
    if writer:
        writer.release()
    print("saved", out_dir)


if __name__ == "__main__":
    main()
