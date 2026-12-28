"""Inspect wrist excursions in the released MuJoCo model. No device or launch path."""
import argparse
from collections import deque
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import Config, require
from imu import body_rotation
from pose_geometry import reconstruct


def simulate(cfg, models, initial, delay, held):
    from motion_controller.core import Controller, Pad
    from motion_controller.simulation import Scene
    scene = Scene(cfg.bundle)
    m = scene.m
    require(m.nu == 31 and abs(m.opt.timestep - .002) < 1e-10, "Unexpected model")
    d = mj.MjData(m)
    d.qpos[:] = initial
    d.ctrl[:] = initial[7:]
    cfg.check_preview(d.ctrl)
    mj.mj_forward(m, d)
    ctrl = Controller(models)
    queue = deque(d.ctrl.copy() for _ in range(delay))
    axes = [cfg.motors.index(f"{side}_wrist_{axis}_motor")
            for side in ("left", "right") for axis in ("pitch", "roll")]
    excursions = []
    events = []
    minimum = np.inf
    end = "No settled handoff"
    for step in range(9000):
        pos, speed = cfg.kin.motors(d.qpos[7:], d.qvel[6:])
        require(np.isfinite(pos).all() and np.isfinite(speed).all(), "Nonfinite simulation")
        excess = np.maximum(pos - cfg.hard_high, cfg.hard_low - pos)
        excursions.append(excess[axes].copy())
        other = [int(k) for k in np.flatnonzero(excess > 0) if k not in axes]
        fast = np.flatnonzero(abs(speed) > cfg.speed)
        if other or len(fast):
            end = dict(time_s=step*.002,
                       position_excess_rad={cfg.motors[k]: float(excess[k]) for k in other},
                       speed_rad_s={cfg.motors[k]: float(speed[k]) for k in fast})
            break
        if step % 10 == 0:
            state = scene.feedback(d, step == 0)
            try:
                command = ctrl.step(step*.002, state, Pad(), d.ctrl)
            except RuntimeError as exc:
                end = str(exc)
                break
            if not events or events[-1][1] != ctrl.mode:
                events.append([step, ctrl.mode])
            if ctrl.mode == "VELOCITY" and step-events[-1][0] >= 1000:
                end = "Settled" if state.upright and state.stationary else "Unstable"
                break
        if not held or step % 10 == 0:
            target = np.clip(ctrl.inner(command, d.qpos[7:], d.qvel[6:]), cfg.low, cfg.high)
        queue.append(target)
        applied = queue.popleft()
        cfg.check_preview(applied)
        mp = cfg.kin.motors(applied)
        minimum = min(minimum, float(np.minimum(cfg.hard_high-mp, mp-cfg.hard_low).min()))
        d.ctrl[:] = applied
        mj.mj_step(m, d)
        require(not any(w.number for w in d.warning), "MuJoCo warning")
    warnings = {}
    for index, values in zip(axes, np.asarray(excursions).T):
        hits = np.flatnonzero(values > 0)
        if len(hits):
            spans = np.split(hits, np.flatnonzero(np.diff(hits) != 1)+1)
            warnings[cfg.motors[index]] = dict(first_s=float(hits[0])*.002,
                peak_rad=float(max(values)), longest_ms=2*max(map(len, spans)),
                duration_ms=2*len(hits), episodes=len(spans))
    return dict(held_target=held, delay_ms=delay*2, events_step_mode=events,
                elapsed_s=step*.002, end=end, wrist_warnings=warnings,
                minimum_motor_target_margin_rad=minimum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release")
    parser.add_argument("capture", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    cfg = Config(args.release)
    from motion_controller.core import Models
    from motion_controller.simulation import Scene
    require(mj.__version__ == "3.17.0", "Unexpected MuJoCo version")
    info = json.loads((args.capture/"report.json").read_text())
    require(info["capture_passed"] and info["disabled_observed"] == 31, "Invalid capture")
    rows = np.loadtxt(args.capture/"state.csv", delimiter=",", skiprows=1)
    require(rows.shape == (401,75) and np.isfinite(rows).all(), "Invalid states")
    row = rows[-1]
    start = reconstruct(Scene(cfg.bundle), cfg.kin.joints(row[3:34]),
                        body_rotation(row[65:72])).qpos.copy()
    models = Models(cfg.bundle)
    report = dict(scope="MuJoCo diagnostic only", motor_io=False, authorization=False,
                  capture=args.capture.name, timestep_ms=2,
                  limitations=["Release position actuators without CAN quantization",
                               "Fixed target delays and an inferred flat floor"],
                  cases=[])
    for held in (False, True):
        for delay in (0,3,6,10):
            result = simulate(cfg, models, start, delay, held)
            print(held, delay*2, result["elapsed_s"], result["end"], flush=True)
            report["cases"].append(result)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
