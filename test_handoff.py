"""Deterministic checks for the simulation-only handoff."""

from pathlib import Path

import numpy as np
import pytest

from sprite.handoff import DEFAULT_VELOCITY, HandoffSimulator, Pad, Remote, Velocity
from sprite.handoff_study import TICKS, measure, scenario
from sprite.rise import sample_starts

EXPORT = Path("runs/lafan40/eval_001500/onnx")


def test_permission_is_not_carried_between_modes():
    pad = Remote()
    pad.update(0, Pad(0), False)
    for i in range(1, 4):
        assert not pad.update(i, Pad(i, True, (0.4, 0, 0)), True).any()
    pad.update(4, Pad(4), True)
    assert not pad.update(5, Pad(5, True, (0.4, 0, 0)), True).any()
    assert not pad.enabled
    pad.update(6, Pad(6), True)
    pad.update(7, Pad(7, True), True)
    assert pad.update(8, Pad(8, True, (0.4, 0, 0)), True)[0] > 0


@pytest.mark.parametrize(
    "bad",
    [None, Pad(20, True, connected=False), Pad(9, True), Pad(21, True), Pad(20, True, (np.nan, 0, 0))],
)
def test_brake_and_require_a_new_centered_press(bad):
    remote = Remote()
    remote.update(0, Pad(0), True)
    remote.update(1, Pad(1, True), True)
    for i in range(2, 20):
        cmd = remote.update(i, Pad(i, True, (0.4, 0, 0)), True)
    assert 0 < remote.update(20, bad, True)[0] < cmd[0]
    for i in range(21, 50):
        cmd = remote.update(i, Pad(i, True, (0.4, 0, 0)), True)
    assert not remote.enabled and not cmd.any()
    remote.update(50, Pad(50), True)
    remote.update(51, Pad(51, True), True)
    assert remote.enabled


def test_operator_stop_latches_before_authorization():
    remote = Remote()
    with pytest.raises(RuntimeError):
        remote.update(0, Pad(0, stop=True), False)
    with pytest.raises(RuntimeError):
        remote.update(1, Pad(1), True)


def test_velocity_history_is_term_major():
    actor = Velocity.__new__(Velocity)
    actor.q0 = np.full(31, 1.0, dtype="f")
    actor.reset()

    def step(q):
        return actor.observe(
            np.full(31, q),
            np.arange(31),
            np.array([2.0, 3.0, 4.0]),
            np.array([0.0, 0.0, -1.0]),
            [0.4, 0.1, 0.3],
        )[0]

    first = step(2.0)
    assert first.shape == (993,) and np.all(first[:310] == 1) and not first[620:930].any()
    actor.raw[:] = 0.5
    second = step(3.0)
    assert np.all(second[:279] == 1) and np.all(second[279:310] == 2)
    assert not second[620:899].any() and np.all(second[899:930] == 0.5)
    np.testing.assert_allclose(second[990:], [0.4, 0.1, 0.3])
    actor.reset()
    assert not step(2.0)[620:930].any()


@pytest.mark.skipif(
    not (EXPORT / "actor.onnx").exists() or not (DEFAULT_VELOCITY / "policy.onnx").exists(),
    reason="Both local ONNX releases required",
)
def test_continuous_state_and_delayed_admission():
    sim = HandoffSimulator(EXPORT)
    start = sample_starts(sim, 832105, 99)[0][98]
    noise = 8321050098
    rise = sim.stand(start, noise, True)
    live = sim.live
    assert live is not None
    begin = live.time
    friction = sim.m.geom_friction.copy()
    result, trace = sim.transfer(live, rise, scenario(), stress=noise, challenge=True)
    assert result["status"] == "complete" and measure(trace)["tracking"]
    assert sim.live is live and live.time == pytest.approx(begin + TICKS / 50)
    np.testing.assert_array_equal(sim.m.geom_friction, friction)
    assert result["speed_ratio"] <= 1 and result["overlap_mm"] == 0
    with pytest.raises(ValueError):
        sim.transfer(live, rise, scenario())
