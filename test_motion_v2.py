"""Offline regression checks for the isolated simulation profile and wrist telemetry."""

from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest

from motion_controller.wrist_trace import trace
from sprite.v2 import OVERRIDES


def test_v2_controls():
    assert len(OVERRIDES) == 10
    for side in ("left", "right"):
        for joint in ("shoulder_yaw", "elbow"):
            assert OVERRIDES[f"{side}_{joint}_joint"] == (30.0, 1.2, 12.5)
        for axis in ("yaw", "pitch", "roll"):
            assert OVERRIDES[f"{side}_wrist_{axis}_joint"] == (10.0, 0.5, 3.0)
    subprocess.run([sys.executable, "-m", "sprite.v2", "check"], check=True)


def test_v1_roll_reaction(tmp_path):
    bundle = Path("runs/controller/bundle")
    if not (bundle / "replay.npz").exists():
        pytest.skip("Requires the v1 demo bundle")
    path = tmp_path / "trace.csv"
    trace(bundle, path, "left_wrist_roll")
    data = np.genfromtxt(path, delimiter=",", names=True)
    engaged = data["limit_nm"] > 1e-6
    assert (data["target_deg"] > data["lower_deg"]).all()
    assert (data["motor_nm"][engaged] > 0).all()
    assert (data["floor_nm"][engaged] < 0).mean() > 0.85
    assert 1.45 < engaged.sum() * 0.002 < 1.53
    assert abs(data["other_constraint_nm"]).max() < 1e-6
