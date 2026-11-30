"""Drawing of detections as 'Cone, 1.5m' labels."""

from __future__ import annotations

import cv2
import numpy as np

# BGR colours per class id
COLOURS = {0: (0, 140, 255), 1: (0, 220, 255), 2: (40, 40, 230)}


def format_label(label: str, range_m: float) -> str:
    return f"{label}, {range_m:.1f}m"


def draw(image: np.ndarray, results, thickness: int | None = None) -> np.ndarray:
    """results: iterable of NavResult (see pipeline.py). Returns a new image."""
    out = image.copy()
    h = out.shape[0]
    t = thickness or max(1, round(h / 360))
    font_scale = max(0.4, h / 1100)
    for r in results:
        x1, y1, x2, y2 = map(int, r.detection.xyxy)
        colour = COLOURS.get(r.detection.class_id, (0, 255, 0))
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, t)
        text = format_label(r.label, r.distance.range_m)
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, t)
        ty = y1 - 4 if y1 - th - 6 > 0 else y2 + th + 4
        cv2.rectangle(out, (x1, ty - th - 3), (x1 + tw + 4, ty + base - 1), colour, -1)
        cv2.putText(out, text, (x1 + 2, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), t,
                    cv2.LINE_AA)
    return out
