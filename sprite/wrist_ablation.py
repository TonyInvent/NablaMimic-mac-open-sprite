"""Isolate torque and gain changes on the same v1 actor and initial state."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from motion_controller.core import Controller, Models, Pad
from motion_controller.simulation import Scene
from .v2 import OVERRIDES


def run(bundle, case):
    plant = Scene(bundle)
    m = plant.m
    models = Models(bundle)
    p = models.p
    for i, name in enumerate(p["joints"]):
        if name not in OVERRIDES or case == "baseline":
            continue
        if case != "all" and i != 20:
            continue
        kp, kd, limit = OVERRIDES[name]
        if case != "gains_only":
            p["effort"][i] = limit
            m.actuator_forcerange[i] = m.jnt_actfrcrange[i + 1] = [-limit, limit]
        if case != "cap_only":
            p["kp"][i] = m.actuator_gainprm[i, 0] = kp
            p["kd"][i] = kd
            m.actuator_biasprm[i, 1:3] = [-kp, -kd]
    if case == "all":
        p["gains"][2:4] = 1
    d = mj.MjData(m)
    d.qpos[:] = plant.starts[0]
    d.ctrl[:] = d.qpos[7:]
    mj.mj_forward(m, d)
    c = Controller(models)
    j = m.joint("robot/left_wrist_roll_joint")
    k = int(j.dofadr[0])
    trajectory = []
    while c.mode == "RISE":
        s = plant.feedback(d, c.t == 0)
        target = c.step(c.t / 50, s, Pad(), d.ctrl)
        if c.mode != "RISE":
            break
        for _ in range(10):
            d.ctrl[:] = c.inner(target, d.qpos[7:], d.qvel[6:])
            if case in ("gains_only", "roll_only"):
                # Remove the v1 software attenuation only on the test axis.
                center = d.qpos[27] + p["kd"][20] / p["kp"][20] * d.qvel[k]
                width = p["effort"][20] / p["kp"][20]
                d.ctrl[20] = np.clip(target[20], center - width, center + width)
            angle = d.qpos[27]
            mj.mj_step(m, d)
            mask = (d.efc_type == int(mj.mjtConstraint.mjCNSTR_LIMIT_JOINT)) & (d.efc_id == j.id)
            trajectory.append([angle, d.qfrc_actuator[k], d.efc_force[mask].sum()])
    q, tau, reaction = np.array(trajectory).T
    return dict(
        case=case,
        min_deg=np.rad2deg(q.min()),
        max_deg=np.rad2deg(q.max()),
        peak_motor_nm=abs(tau).max(),
        peak_limit_nm=reaction.max(),
        reaction_ms=int((reaction > 1e-6).sum() * 2),
        at_330_deg=np.rad2deg(q[1650]),
        transfer_tick=c.t - 1,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    for case in ("baseline", "cap_only", "gains_only", "roll_only", "all"):
        print(json.dumps(run(args.bundle, case)))
