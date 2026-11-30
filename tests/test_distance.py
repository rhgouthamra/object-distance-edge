"""Geometry checks: project a known object with the pinhole model and recover its distance."""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from navdet.config import load_camera_config  # noqa: E402
from navdet.distance import (Camera, depth_from_disparity, depth_from_ground_contact,  # noqa: E402
                             estimate_distance)


@pytest.fixture
def cam():
    return Camera.from_config(load_camera_config(), 1280, 720)


def project_box(cam, X, Z, H, on_ground_at=None):
    """Box of an object of height H at lateral X, depth Z; bottom on the road if on_ground_at=h_cam."""
    u = cam.cx + cam.fx * X / Z
    h_px = cam.fy * H / Z
    v_bottom = cam.cy + cam.fy * (on_ground_at or 0.0) / Z
    return (u - 10, v_bottom - h_px, u + 10, v_bottom)


def test_focal_from_sensor(cam):
    # 3.04 mm / 1.12 um = 2714.3 px at 3280 px  ->  * 1280/3280 = 1059.3 px
    assert cam.fx == pytest.approx(1059.3, abs=0.1)
    assert cam.hfov_deg == pytest.approx(62.2, abs=0.1)


@pytest.mark.parametrize("Z", [1.5, 3.2, 10.0, 25.0])
def test_known_height_recovers_depth(cam, Z):
    box = project_box(cam, X=0.8, Z=Z, H=0.7, on_ground_at=cam.height_m)
    d = estimate_distance(cam, box, real_height_m=0.7)
    assert d.depth_m == pytest.approx(Z, rel=1e-6)
    assert d.lateral_m == pytest.approx(0.8, rel=1e-6)
    assert d.range_m == pytest.approx(math.hypot(0.8, Z), rel=1e-6)
    if box[3] < cam.height - 2:
        assert d.ground_depth_m == pytest.approx(Z, rel=1e-6)  # both methods agree on a flat road
    else:
        # closer than h*fy/(H_img - cy) = 3.85 m the road contact point is below the frame
        assert d.ground_depth_m is None


def test_ground_contact_above_horizon_is_none(cam):
    assert depth_from_ground_contact(cam, cam.cy - 5) is None


def test_ground_contact_truncated_box_is_none(cam):
    assert depth_from_ground_contact(cam, cam.height - 1) is None


def test_stereo_depth():
    assert depth_from_disparity(700.0, 0.12, 28.0) == pytest.approx(3.0)
