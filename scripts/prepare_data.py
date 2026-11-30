"""Build the merged YOLO dataset (classes: 0 cone, 1 barrier, 2 stop_sign).

Sources
  bdd    BDD100K train/val images + official labels; stop signs picked out of the
         'traffic sign' boxes with a COCO-pretrained YOLOv8n (see navdet/data/bdd.py)
  coco   COCO val2017 images that contain stop signs
  cones  Roadwork Cones dataset (Hugging Face: StarLineResearch/Roadwork_Cones_Dataset)

Example:
    python scripts/prepare_data.py --out D:/nav_data/navdet_yolo --sources bdd coco cones \
        --bdd-root D:/Final_year/Dataset/bd100k --coco-root D:/Final_year/Dataset \
        --cones-root D:/nav_data/roadwork_cones/roadwork_cones_dataset.zip
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from navdet.data.common import YoloWriter  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", nargs="+", default=["bdd", "coco", "cones"])
    ap.add_argument("--bdd-root", default="D:/Final_year/Dataset/bd100k")
    ap.add_argument("--bdd-scan-train", type=int, default=8000, help="BDD train images with signs to scan")
    ap.add_argument("--bdd-scan-val", type=int, default=2000)
    ap.add_argument("--coco-root", default="D:/Final_year/Dataset")
    ap.add_argument("--cones-root", default="D:/nav_data/roadwork_cones/roadwork_cones_dataset.zip",
                    help="the downloaded zip (read directly, no extraction needed)")
    ap.add_argument("--cones-max-train", type=int, default=3000)
    ap.add_argument("--cones-max-val", type=int, default=600)
    ap.add_argument("--coco-weights", default="yolov8n.pt", help="COCO-pretrained model used to verify stop signs")
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--oversample-stop", type=int, default=4,
                    help="list stop-sign training images k times (rare class)")
    args = ap.parse_args()

    writer = YoloWriter(Path(args.out), max_side=args.max_side)

    if "coco" in args.sources:
        from navdet.data import coco
        root = Path(args.coco_root)
        n = coco.convert(root / "val2017.zip", root / "annotations_trainval2017/annotations/instances_val2017.json",
                         writer)
        print(f"coco: {n} stop-sign images")

    if "bdd" in args.sources:
        from navdet.data import bdd
        root = Path(args.bdd_root)
        for split, limit in (("train", args.bdd_scan_train), ("val", args.bdd_scan_val)):
            pos, neg = bdd.convert(root / split / "images",
                                   root / split / "annotations" / f"bdd100k_labels_images_{split}.json",
                                   split, writer, args.coco_weights, scan_limit=limit)
            print(f"bdd {split}: {pos} images with stop signs, {neg} sign-only negatives")

    if "cones" in args.sources:
        from navdet.data import cones
        n_tr, n_va = cones.convert(Path(args.cones_root), writer, args.cones_max_train, args.cones_max_val)
        print(f"cones: {n_tr} train, {n_va} val")

    print("data.yaml:", writer.write_yaml(oversample={2: args.oversample_stop} if args.oversample_stop > 1 else None))
    for (src, split), n in sorted(writer.counts.items()):
        print(f"  {src:6s} {split:5s} {n}")


if __name__ == "__main__":
    main()
