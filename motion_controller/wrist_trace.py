"""Split generalized wrist torque into floor, limit, motor and residual terms."""

import argparse
import csv
from pathlib import Path

import mujoco as mj
import numpy as np

from .core import Controller, Models, Pad
from .simulation import Scene


def trace(bundle, out, joint):
    scene = Scene(bundle)
    m = scene.m
    c = Controller(Models(bundle))
    j = m.joint("robot/" + joint + "_joint")
    i, k = int(j.qposadr[0]) - 7, int(j.dofadr[0])
    lo, hi = j.range
    d = mj.MjData(m)
    d.qpos[:] = scene.starts[0]
    d.ctrl[:] = d.qpos[7:]
    mj.mj_forward(m, d)
    rows = []
    generalized = np.zeros(m.nv)
    with np.load(bundle / "replay.npz") as rec:
        recorded = rec["qpos"]
    while c.mode == "RISE":
        s = scene.feedback(d, c.t == 0)
        np.testing.assert_allclose(d.qpos, recorded[c.t], atol=1e-6, rtol=0)
        target = c.step(c.t / 50, s, Pad(), d.ctrl)
        if c.mode != "RISE":
            break
        for _ in range(10):
            d.ctrl[:] = c.inner(target, d.qpos[7:], d.qvel[6:])
            t, angle, omega = d.time, d.qpos[7 + i], d.qvel[k]
            mj.mj_step(m, d)
            # Map only ground contact rows to generalized torque, including friction.
            floor_rows = np.zeros(d.nefc)
            for contact in d.contact:
                start = contact.efc_address
                if scene.floor in contact.geom and start >= 0:
                    n = contact.dim
                    if mj.mj_isPyramidal(m) and n > 1:
                        n = 2 * (n - 1)
                    floor_rows[start : start + n] = d.efc_force[start : start + n]
            mj.mj_mulJacTVec(m, d, generalized, floor_rows)
            floor = generalized[k]
            limit_rows = np.where(
                d.efc_type == int(mj.mjtConstraint.mjCNSTR_LIMIT_JOINT), d.efc_force, 0.0
            )
            mj.mj_mulJacTVec(m, d, generalized, limit_rows)
            limit = generalized[k]
            rows.append(
                dict(
                    time_s=t,
                    angle_deg=np.rad2deg(angle),
                    target_deg=np.rad2deg(target[i]),
                    lower_deg=np.rad2deg(lo),
                    upper_deg=np.rad2deg(hi),
                    speed_rad_s=omega,
                    floor_nm=floor,
                    limit_nm=limit,
                    motor_nm=d.qfrc_actuator[k],
                    other_constraint_nm=d.qfrc_constraint[k] - floor - limit,
                )
            )
    with out.open("x") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--joint", default="left_wrist_roll")
    trace(**vars(ap.parse_args()))
