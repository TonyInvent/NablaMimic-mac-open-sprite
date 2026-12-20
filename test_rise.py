"""Regression checks for the simulation-only supine controller."""

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sprite.rise import PREVIOUS_A, Profile, Simulator, TUNED, align, offsets, sample_starts

EXPORT = Path("runs/lafan40/eval_001500/onnx")


def test_yaw_alignment_when_supine():
    ref = np.zeros(38)
    q = ref.copy()
    supine = Rotation.from_euler("y", -90, degrees=True)
    ref[3:7] = supine.as_quat(scalar_first=True)
    pose = Rotation.from_euler("z", 123, degrees=True) * supine
    q[3:7] = pose.as_quat(scalar_first=True)
    np.testing.assert_allclose(align(q, ref) @ pose.as_matrix(), supine.as_matrix(), atol=1e-12)


def test_offsets_only_during_rise():
    assert not offsets(Profile()).any()
    delta = offsets(TUNED)
    assert delta.shape == (401, 31)
    assert not delta[:51].any()
    assert not delta[288:].any()
    assert delta[105, 3] < 0
    assert delta[235, 21] > 0
    assert delta[265, 14] < 0


@pytest.mark.skipif(not (EXPORT / "actor.onnx").exists(), reason="Local ONNX export required")
def test_continuous_dance_and_delayed_commands(tmp_path):
    sim = Simulator(EXPORT)
    poses, _ = sample_starts(sim, 197347, 87)
    friction = sim.m.geom_friction.copy()
    for idx in (19, 86):
        trace = tmp_path / f"{idx}.npz"
        result = sim.run(poses[idx], save=trace, stress=1973470000 + idx)
        assert result["success"]
        assert result["stayed"] == 150 and result["done"] == 750
        np.testing.assert_array_equal(friction, sim.m.geom_friction)
        with np.load(trace) as data:
            np.testing.assert_array_equal(data["q"][0], poses[idx])
            ticks = result["up"] + 150 + TUNED.blend + 750
            assert data["q"].shape == (ticks + 1, 38)
            assert data["vel"].shape == (ticks * 10, 31)
            assert data["depth"].max() == 0
            assert (data["vel"] / sim.speed).max() <= 1.0
            assert data["tor"].max() <= 26.000001


@pytest.mark.skipif(not (EXPORT / "actor.onnx").exists(), reason="Local ONNX export required")
def test_right_elbow_clearance():
    sim = Simulator(EXPORT)
    poses, _ = sample_starts(sim, 711204, 93)
    result = sim.run(poses[92], PREVIOUS_A, stress=7112040092)
    assert result["success"] and result["corrections"] > 0
    assert result["mm"] == result["post"]["mm"] == 0
    assert max(result["speed"], result["post"]["speed"]) <= 1.0


@pytest.mark.skipif(not (EXPORT / "actor.onnx").exists(), reason="Local ONNX export required")
def test_wrist_and_waist_metrics(tmp_path):
    sim = Simulator(EXPORT)
    q = sample_starts(sim, 41518, 28)[0][27]
    before = sim.run(q, PREVIOUS_A)
    after = sim.run(q, TUNED, save=tmp_path / "replay.npz")
    assert before["success"] and after["success"]
    for key in (
        "wrist_excess_deg",
        "wrist_time_ms",
        "wrist_sat_pct",
        "waist_sat_ms",
        "waist_long_ms",
        "waist_rms",
        "sat",
    ):
        assert after[key] < before[key], key
    with np.load(tmp_path / "replay.npz") as trace:
        rise = slice(0, after["up"] * 10)
        yaw = trace["tor"][rise, 13]
        excursions = trace["excess"][rise][:, [19, 20, 26, 27]]
        assert after["waist_sat_ms"] == 2 * np.count_nonzero(yaw >= 0.999 * 5.0)
        np.testing.assert_allclose(after["wrist_excess_deg"], np.rad2deg(excursions.max()))
        assert after["wrist_time_ms"] == 2 * np.count_nonzero(np.rad2deg(excursions.max(1)) > 1.0)
        assert after["wrist_time_ms"] <= after["wrist_any_ms"]


@pytest.mark.skipif(not (EXPORT / "actor.onnx").exists(), reason="Local ONNX export required")
def test_cross_step_bias_and_latency():
    sim = Simulator(EXPORT)
    poses, _ = sample_starts(sim, 962002, 95)
    for i in [32, 41, 44, 82, 94]:
        r = sim.run(poses[i], stress=9620020000 + i, challenge=True)
        assert r["success"]
        assert r["mm"] == r["post"]["mm"] == 0
        assert max(r["speed"], r["post"]["speed"]) <= 1.0
