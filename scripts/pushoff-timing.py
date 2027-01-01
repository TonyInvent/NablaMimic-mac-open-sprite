"""Paired offline sensitivity test using historical bus timing and lab joint bounds."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/push"
sys.path.insert(0, str(OUT / "base"))
from motion_controller.core import Controller, Models, Pad
from motion_controller.simulation import Scene


def init(stack=None):
    global env, schedules, lo, hi, policies
    env = Scene(OUT / "base/bundle")
    policies = stack if stack is not None else {k: Models(OUT / k / "bundle") for k in ("base", "candidate")}
    data = ROOT / "results/controller-v2/hardware/00PvNakb/replays/timing.npz"
    with np.load(data) as z:
        schedules = [
            np.rint(z["first_call_ns"].min(1) / 2e6).astype(int),
            np.rint(z["tx_receipt_ns"].max(1) / 2e6).astype(int),
        ]
    with (ROOT / "runtime/hardware/joints.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert [r["joint_name"] for r in rows] == policies["base"].p["joints"].tolist()
    lo, hi = np.array(
        [[float(r["position_min_rad"]), float(r["position_max_rad"])] for r in rows]
    ).T


def run(job):
    name, i = job
    m = env.m
    m.geom_friction[env.floor, 0] = [0.85, 1, 1.15][i % 3]
    d = mj.MjData(m)
    d.qpos[:] = env.starts[i]
    d.ctrl[:] = d.qpos[7:]
    mj.mj_forward(m, d)
    c = Controller(policies[name])
    prev = d.ctrl.copy()
    status = "timeout"
    schedule = schedules[i % 2]
    velocity = None
    foot = hand = 0.0
    for t in range(850):
        s = env.feedback(d, t == 0)
        try:
            cmd = c.step(t / 50, s, Pad(), d.ctrl)
        except RuntimeError as exc:
            status = str(exc)
            break
        if c.mode == "VELOCITY":
            if velocity is None:
                velocity = t
            if t >= velocity + 100:
                status = "balance" if c.still >= 20 else "unsettled"
                break
        req = np.clip(c.inner(cmd, s.q, s.dq), lo, hi)
        lag = int(schedule[t]) if t < 400 else 6
        for k in range(10):
            d.ctrl[:] = prev if k < lag else req
            mj.mj_step(m, d)
            if 230 <= t < 250:
                side = d.xmat[env.root].reshape(3, 3)[:2, 1]
                axis = np.array([side[1], -side[0], 0]) / np.linalg.norm(side)
                for j, ct in enumerate(d.contact):
                    if env.floor not in ct.geom:
                        continue
                    g = int(ct.geom[0] == env.floor)
                    vec = np.zeros(6)
                    mj.mj_contactForce(m, d, j, vec)
                    impulse = (
                        float(axis @ (ct.frame.reshape(3, 3).T @ vec[:3]))
                        * (2 * g - 1)
                        * m.opt.timestep
                    )
                    if ct.geom[g] in env.feet:
                        foot += impulse
                    elif "wrist" in m.geom(ct.geom[g]).name:
                        hand += impulse
        prev = req
    return dict(
        name=name,
        index=i,
        first_send=i % 2 == 0,
        foot_Ns=foot,
        hand_Ns=hand,
        status=status,
        confirmed=c.up or None,
        velocity=velocity,
    )


if __name__ == "__main__":
    with (
        ProcessPoolExecutor(8, initializer=init) as pool,
        (OUT / "timing.jsonl").open("x") as f,
    ):
        for row in pool.map(
            run, [(k, i) for i in range(120) for k in ("base", "candidate")]
        ):
            print(json.dumps(row), file=f, flush=True)
