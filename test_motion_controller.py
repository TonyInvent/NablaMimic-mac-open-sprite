"""Local controller tests. These tests never open robot or gamepad devices."""

import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from motion_controller.core import Inputs, Controller, Pad, Feedback, Models
from motion_controller.cli import replay
from motion_controller.scenario import scripted

BUNDLE = Path("runs/controller/bundle")


@pytest.fixture(scope="module")
def models():
    if not (BUNDLE / "rise.onnx").exists():
        pytest.skip("Build the local model bundle first")
    return Models(BUNDLE)


def test_held_button_requires_release_then_two_full_seconds():
    x = Inputs()
    for i in range(150):
        assert not x.update(i / 50, Pad(a=True), True)
    x.update(3, Pad(), True)
    for i in range(151, 251):
        assert not x.update(i / 50, Pad(a=True), True)
    assert x.update(251 / 50, Pad(a=True), True)
    for i in range(252, 401):
        assert not x.update(i / 50, Pad(a=True), True)


@pytest.mark.parametrize("event", ["motion", "disconnect", "stick", "release"])
def test_hold_cancellation(event):
    x = Inputs()
    for i in range(200):
        pad = Pad(a=i > 0)
        if i == 70:
            if event == "stick":
                pad = Pad(axes=(0.3, 0, 0), a=True)
            if event == "release":
                pad = Pad()
            if event == "disconnect":
                pad = Pad(connected=False)
        trigger = x.update(i / 50, pad, not (i == 70 and event == "motion"))
        assert trigger == (event == "release" and i == 171)


def test_no_trigger_while_braking_or_unexpected_rearm():
    x = Inputs()
    x.update(0, Pad(), True)
    x.update(0.02, Pad(lt=True), True)
    for i in range(2, 70):
        x.update(i / 50, Pad((0.4, 0, 0), lt=True), False)
    assert x.cmd[0] > 0
    for i in range(70, 250):
        assert not x.update(i / 50, Pad(a=True), True)
    assert not x.cmd.any()
    x.update(5, Pad(connected=False), True)
    x.update(5.02, Pad(lt=True), True)
    assert not x.armed
    x.update(5.04, Pad(), True)
    x.update(5.06, Pad(lt=True), True)
    assert x.armed


def test_fault_latches(models):
    c = Controller(models)
    with pytest.raises(RuntimeError):
        c.step(0, None, Pad(stop=True), None)
    with pytest.raises(RuntimeError):
        c.step(0.02, None, Pad(), None)
    assert c.mode == "FAULT"


def test_invalid_start_rejected(models):
    c = Controller(models)
    s = Feedback(
        np.zeros(31), np.zeros(31), np.zeros(3), np.eye(3), np.eye(3), False, True, True, 0.1, 0.1
    )
    with pytest.raises(RuntimeError, match="Supine"):
        c.step(0, s, Pad(), np.zeros(31))


def test_complete_replay(models):
    replay(BUNDLE, models)


def test_pocket_funk_packing_matches_export(models):
    file = Path("../xmimic-open-sprite/policies/pocket-funk-floor/replay.npz")
    if not file.exists():
        pytest.skip("XMimic reference required")
    c = Controller(models)
    from scipy.spatial.transform import Rotation

    with np.load(file) as z:
        q, v, act, obs = [z[k] for k in ("qpos", "qvel", "action", "obs")]
    for i in range(960):
        s = SimpleNamespace(
            root=Rotation.from_quat(q[i, 3:7], scalar_first=True).as_matrix(),
            q=q[i, 7:],
            dq=v[i, 6:],
            gyro=v[i, 3:6],
        )
        c.dance(s)
        np.testing.assert_allclose(c.h[-1], obs[i].reshape(-1, 105)[-1], atol=2e-5)
        np.testing.assert_allclose(c.raw, act[i], atol=0.005)
        c.raw = act[i]


def test_xbox_kernel_events(monkeypatch):
    import struct
    from motion_controller import xbox

    reader = xbox.Xbox("unused")
    reader.fd = 22
    reader.ids = [0, 4, 5]
    reader.axes = {}
    reader.buttons = {}
    reader.lt = False
    events = [(2, k, v) for k, v in [(0, 0), (1, -32767), (2, 0), (5, 32767)]] + [
        (1, 0, 1),
        (1, 4, 0),
        (1, 5, 0),
    ]

    def read(fd, size):
        if not events:
            raise BlockingIOError
        kind, k, v = events.pop(0)
        return struct.pack("=IhBB", 0, v, kind, k)

    monkeypatch.setattr(xbox.os, "read", read)
    monkeypatch.setattr(xbox.fcntl, "ioctl", lambda *args: None)
    pad = reader()
    assert pad.a and pad.lt and pad.axes == (1, 0, 0)
    assert not reader().stop


def test_shadow_round_trip(models, monkeypatch, capsys):
    import io
    from dataclasses import asdict
    from motion_controller.cli import shadow

    with np.load(BUNDLE / "replay.npz") as data:
        z = dict(data)

    def records():
        for i in range(len(z["qpos"])):
            f = z["flags"][i]
            yield json.dumps(
                dict(
                    seq=i,
                    time=i / 50,
                    healthy=True,
                    q=z["qpos"][i, 7:].tolist(),
                    dq=z["qvel"][i, 6:].tolist(),
                    gyro=z["qvel"][i, 3:6].tolist(),
                    root=z["root"][i].tolist(),
                    waist=z["waist"][i].tolist(),
                    supine=bool(f[0]),
                    upright=bool(f[1]),
                    stationary=bool(f[2]),
                    hip_heel=f[3],
                    hip_elbow=f[4],
                    pad=asdict(scripted(i)),
                    applied=z["applied"][i].tolist(),
                )
            )

    monkeypatch.setattr("sys.stdin", io.StringIO("\n".join(records())))
    shadow(models, None)
    rows = list(map(json.loads, capsys.readouterr().out.splitlines()))
    assert [r["mode"] for r in rows] == list(z["mode"])
    np.testing.assert_allclose([r["preview_target"] for r in rows], z["target"], atol=0.005)


def test_compact_rise_all_reachable_frames(models, tmp_path):
    import hashlib
    import onnxruntime as ort
    from motion_controller.compact import COUNT, START, compact
    from motion_controller.core import COMPACT_DIGESTS

    path = tmp_path / "rise.onnx"
    compact(BUNDLE / path.name, path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == COMPACT_DIGESTS[path.name]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    trimmed = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(39126)
    for i in range(COUNT):
        inputs = dict(
            history=rng.standard_normal((1, 10, 99)).astype("f"), waist=np.eye(3, dtype="f")[None]
        )
        full = models.rise.run(None, dict(inputs, frame=np.array([START + i], np.int64)))
        actual = trimmed.run(None, dict(inputs, frame=np.array([i], np.int64)))
        np.testing.assert_array_equal(full, actual)
