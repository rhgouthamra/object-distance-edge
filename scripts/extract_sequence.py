"""Pull a run of consecutive frames (one camera, one driving session) out of the
Roadwork Cones zip, for the optical-flow tracking demo. Uses the *test* split only,
so the frames were never seen in training.

Example:
    python scripts/extract_sequence.py --out D:/nav_data/cone_sequence --frames 60
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from navdet.data.cones import PREFIX, find_zip, load_annotations  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", default="D:/nav_data/roadwork_cones/roadwork_cones_dataset.zip")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--width", type=int, default=1280)
    args = ap.parse_args()

    zp = find_zip(Path(args.zip))
    df = load_annotations(zp)
    df = df[df.image_path.str.startswith("test/")].copy()
    df["cam"] = df.image_path.str.split("/").str[1]
    per_img = df.groupby("image_path").agg(t=("timestamp_ns", "first"), cam=("cam", "first"),
                                           cones=("label", lambda s: (s == "cone").sum())).reset_index()
    best = None
    for cam, g in per_img.groupby("cam"):
        g = g.sort_values("t").reset_index(drop=True)
        gaps = g.t.diff().fillna(0) / 1e9
        # windows of consecutive frames with no gap > 0.5 s; pick the one with the most cones
        for start in range(0, max(1, len(g) - args.frames)):
            win = g.iloc[start:start + args.frames]
            if len(win) < args.frames or gaps.iloc[start + 1:start + args.frames].max() > 0.5:
                continue
            score = int(win.cones.sum())
            if score > 0 and (best is None or score > best[0]):
                best = (score, win.image_path.tolist(), cam)
    if best is None:
        raise SystemExit("no continuous window found")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp) as z:
        for i, p in enumerate(best[1]):
            img = cv2.imdecode(np.frombuffer(z.read(PREFIX + p), np.uint8), cv2.IMREAD_COLOR)
            s = args.width / img.shape[1]
            img = cv2.resize(img, (args.width, round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out / f"{i:04d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"wrote {len(best[1])} frames from {best[2]} ({best[0]} cone boxes) to {out}")


if __name__ == "__main__":
    main()
