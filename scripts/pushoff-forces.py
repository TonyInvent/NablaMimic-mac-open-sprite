"""Integrate nominal sagittal contact forces and audit 500 Hz ankle feedback."""

import csv
from pathlib import Path
import sys
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/push"
sys.path.insert(0, str(ROOT / "runtime"))
from bridge import Config


def evaluate(cfg, variant):
    from motion_controller.core import Models, Controller, Pad
    from motion_controller.simulation import Scene

    b = OUT / variant / "bundle"
    actors = Models(b)
    scene = Scene(b)
    c = Controller(actors)
    m = scene.m
    d = mj.MjData(m)
    d.qpos[:] = scene.starts[0]
    d.ctrl[:] = d.qpos[7:]
    mj.mj_forward(m, d)
    joints = []
    impulse = []
    for t in range(315):
        cmd = c.step(t / 50, scene.feedback(d, t == 0), Pad(), d.ctrl)
        for k in range(10):
            d.ctrl[:] = c.inner(cmd, d.qpos[7:], d.qvel[6:])
            mj.mj_step(m, d)
            if t < 210 or t >= 282:
                continue
            joints.append(d.qpos[7:].copy())
            # Project the force on the robot along the local horizontal heading.
            side = d.xmat[scene.root].reshape(3, 3)[:2, 1]
            axis = np.array([side[1], -side[0], 0]) / np.linalg.norm(side)
            forces = np.zeros((3, 3))
            for j, contact in enumerate(d.contact):
                if scene.floor not in contact.geom:
                    continue
                idx = int(contact.geom[0] == scene.floor)
                geom = contact.geom[idx]
                vec = np.zeros(6)
                mj.mj_contactForce(m, d, j, vec)
                group = (
                    0
                    if geom in scene.feet
                    else (1 if "wrist" in m.geom(geom).name else 2)
                )
                forces[group] += (2 * idx - 1) * (
                    contact.frame.reshape(3, 3).T @ vec[:3]
                )
            impulse.append([t, k, *(forces @ axis), *forces[:, 2]])
    q = np.array(joints)
    u = cfg.kin.motors(q)
    ids = [4, 5, 12, 13]
    margin = np.minimum(u - cfg.hard_low, cfg.hard_high - u)[:, ids]
    print(variant, "ankle motor feedback margin, rad", margin.min(0))
    a = np.array(impulse)
    print("last hand load > 1 N", a[a[:, 6] > 1, -8:-6][-1])
    for start, end in [(210, 230), (230, 250), (250, 270), (270, 282)]:
        x = a[(a[:, 0] >= start) & (a[:, 0] < end), 2:]
        print(start, end, "Ns", (x.sum(0) * m.opt.timestep).round(3))
    with (OUT / f"{variant}-forces.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "tick",
                "substep",
                "foot_forward_N",
                "hand_forward_N",
                "other_forward_N",
                "foot_up_N",
                "hand_up_N",
                "other_up_N",
            ]
        )
        w.writerows(impulse)


if __name__ == "__main__":
    cfg = Config(OUT / "base")
    for name in ("base", "candidate"):
        evaluate(cfg, name)
