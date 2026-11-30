"""Loading of the class and camera configuration files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


@dataclass(frozen=True)
class ClassInfo:
    id: int
    name: str
    label: str
    real_height_m: float


def load_classes(path: str | Path = CONFIG_DIR / "classes.yaml") -> dict[int, ClassInfo]:
    """Return {class_id: ClassInfo} from configs/classes.yaml."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    classes = {}
    for c in raw["classes"]:
        info = ClassInfo(int(c["id"]), c["name"], c["label"], float(c["real_height_m"]))
        classes[info.id] = info
    return classes


def load_camera_config(path: str | Path = CONFIG_DIR / "camera.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
