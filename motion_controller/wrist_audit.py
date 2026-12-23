"""Measure wrist position and joint-limit reaction at every physics step of a rise."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .core import Controller, Models, Pad
from .simulation import Scene

AXES = np.array([18, 19, 20, 25, 26, 27])
LIMIT = int(mj.mjtConstraint.mjCNSTR_LIMIT_JOINT)


def init(folder):
    global scene, models
    scene, models = Scene(folder), Models(folder)


def audit(index):
    delay, friction = [(0, 1.0), (2, 0.90), (4, 1.12)][index % 3]
    m = scene.m
    m.geom_friction[scene.floor, 0] = friction
    d = mj.MjData(m)
    d.qpos[:] = scene.starts[index]
    d.ctrl[:] = d.qpos[7:]
    mj.mj_forward(m, d)
    ctrl = Controller(models)
    previous = d.ctrl.copy()
    names = models.p["joints"][AXES]
    lo, hi = m.jnt_range[1 + AXES].T
    samples = []
    error = None
    try:
        while ctrl.mode == "RISE":
            s = scene.feedback(d, ctrl.t == 0)
            target = ctrl.step(ctrl.t / 50, s, Pad(), d.ctrl)
            if ctrl.mode != "RISE":
                break
            for k in range(10):
                d.ctrl[:] = ctrl.inner(previous if k < delay else target, d.qpos[7:], d.qvel[6:])
                q = d.qpos[7 + AXES]
                mj.mj_step(m, d)
                # The constraint rows belong to the pre-integration pose.
                ids = np.flatnonzero(d.efc_type == LIMIT)
                reaction = np.zeros(m.njnt)
                reaction[d.efc_id[ids]] = d.efc_force[ids]
                samples.append((q, target[AXES], reaction[1 + AXES], d.qfrc_actuator[6 + AXES]))
                if any(w.number for w in d.warning):
                    raise RuntimeError("Physics warning")
            previous = target
    except RuntimeError as e:
        error = str(e)
    result = dict(index=index, error=error, steps=len(samples), axes={})
    if not samples:
        return result
    q, target, reaction, motor = np.asarray(samples).transpose(1, 0, 2)
    excess = np.maximum(q - hi, lo - q)
    for i, name in enumerate(names):
        result["axes"][name] = dict(
            peak_deg=float(np.rad2deg(abs(q[:, i]).max())),
            excess_deg=float(np.rad2deg(max(0.0, excess[:, i].max()))),
            outside_ms=int(2 * (excess[:, i] > 0).sum()),
            target_outside_ms=int(2 * ((target[:, i] < lo[i]) | (target[:, i] > hi[i])).sum()),
            reaction_ms=int(2 * (reaction[:, i] > 1e-6).sum()),
            reaction_peak_nm=float(abs(reaction[:, i]).max()),
            motor_peak_nm=float(abs(motor[:, i]).max()),
        )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", type=Path)
    ap.add_argument("report", type=Path)
    ap.add_argument("--count", type=int, default=120)
    args = ap.parse_args()
    if not 1 <= args.count <= 120:
        ap.error("Choose 1 to 120 starts")
    with ProcessPoolExecutor(5, initializer=init, initargs=(args.bundle,)) as pool:
        rows = list(pool.map(audit, range(args.count)))
    with args.report.open("x") as f:
        json.dump(rows, f, indent=2, allow_nan=False)
    print("Passed rise", sum(r["error"] is None for r in rows), "/", len(rows))
    for name in rows[0]["axes"]:
        axis = [r["axes"][name] for r in rows if name in r["axes"]]
        print(
            name,
            "outside in",
            sum(a["outside_ms"] > 0 for a in axis),
            "maxima",
            {k: round(max(a[k] for a in axis), 3) for k in axis[0]},
        )
