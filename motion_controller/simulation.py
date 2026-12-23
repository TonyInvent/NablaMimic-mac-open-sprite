"""Exercise the controller with one continuous simulated robot."""

import time
from pathlib import Path
import numpy as np
import mujoco as mj
from .core import Controller, Feedback, HZ

from .scenario import scripted


class Scene:
    def __init__(self, path):
        self.m = m = mj.MjModel.from_binary_path(str(path / "scene.mjb"))
        self.starts = np.load(path / "starts.npy")
        self.root = m.body("robot/pelvis_link").id
        self.waist = m.body("robot/waist_yaw_link").id
        self.floor = m.geom("terrain").id
        self.feet = {m.geom("robot/" + side + "_foot_collision").id for side in ("left", "right")}
        self.hip = m.geom("robot/right_hip_yaw_link_primitive_collision").id
        self.elbow = m.geom("robot/right_elbow_link_primitive_collision").id
        self.heel = m.geom("robot/left_foot_collision").id

    def feedback(self, d, initial):
        m = self.m
        mj.mj_kinematics(m, d)
        R = d.xmat[self.root].reshape(3, 3)
        waist = d.xmat[self.waist].reshape(3, 3)
        ground = {g for c in d.contact if self.floor in c.geom for g in c.geom if g != self.floor}
        upright = bool(ground and ground <= self.feet and d.qpos[2] > 0.38 and R[2, 2] > 0.9)
        stationary = bool(
            ground == self.feet
            and np.linalg.norm(d.qvel[:3]) < 0.10
            and np.linalg.norm(d.qvel[3:6]) < 0.35
        )
        supine = False
        if initial:
            supine = bool(
                ground
                and waist[2, 0] >= np.cos(np.deg2rad(15))
                and not any(self.floor not in c.geom and c.dist < 0 for c in d.contact)
            )
            for side, sign in [("left", 1), ("right", -1)]:
                for limb, gap in [("wrist_roll", 0.16), ("elbow", 0.16), ("ankle_roll", 0.075)]:
                    x = d.body(f"robot/{side}_{limb}_link").xpos - d.xpos[self.waist]
                    if sign * (waist.T @ x)[1] < gap:
                        supine = False
        return Feedback(
            d.qpos[7:],
            d.qvel[6:],
            d.qvel[3:6],
            R,
            waist,
            supine,
            upright,
            stationary,
            mj.mj_geomDistance(m, d, self.hip, self.heel, 0.1, None),
            mj.mj_geomDistance(m, d, self.hip, self.elbow, 0.022, None),
        )


def run(
    scene,
    models,
    index=0,
    save=None,
    pad_source=None,
    limit=3500,
    delay=0,
    friction=1.0,
    sequence=scripted,
):
    m = scene.m
    m.geom_friction[scene.floor, 0] = friction
    d = mj.MjData(m)
    d.qpos[:] = scene.starts[index]
    d.ctrl[:] = d.qpos[7:]
    mj.mj_forward(m, d)
    c = Controller(models)
    prev = d.ctrl.copy()
    records = []
    events = []
    phase = None
    peak = depth = torque = 0.0
    # Record each axis separately. Passive settling can already exceed a soft limit.
    lo, hi = m.jnt_range[1:].T
    initial = np.maximum(0, np.maximum(d.qpos[7:] - hi, lo - d.qpos[7:]))
    maximum = initial.copy()
    after_entry = np.zeros(m.nu)
    commanded = np.zeros(m.nu)
    wrist = [18, 19, 20, 25, 26, 27]
    walked = []
    second = []
    late = []
    dance = 0
    start = time.monotonic()
    while limit is None or c.t < limit:
        t = c.t
        state = scene.feedback(d, t == 0)
        if pad_source is not None:
            time.sleep(max(0, start + t / HZ - time.monotonic()))
            pad = pad_source()
            stamp = time.monotonic() - start
        else:
            pad = sequence(t)
            stamp = t / HZ
        cmd = c.step(stamp, state, pad, d.ctrl)
        if phase != c.mode:
            phase = c.mode
            events.append((t, phase))
            if pad_source is not None:
                print(t, phase, flush=True)
        dance += int(c.mode == "DANCE")
        if save:
            records.append(
                (
                    d.qpos.copy(),
                    d.qvel.copy(),
                    d.ctrl.copy(),
                    state.root.copy(),
                    state.waist.copy(),
                    [state.supine, state.upright, state.stationary, state.hip_heel, state.hip_elbow],
                    cmd.copy(),
                    phase,
                    c.frame,
                    c.pad.cmd.copy(),
                    c.pad.armed,
                    pad.a,
                )
            )
        vx = state.root[:2, 0] @ d.qvel[:2]
        if 18550 <= t < 18600:
            late.append(vx)
        if 950 <= t < 1000:
            walked.append(vx)
        if 3150 <= t < 3200:
            second.append(vx)
        np.maximum(commanded, np.maximum(cmd - hi, lo - cmd), out=commanded)
        for j in range(10):
            d.ctrl[:] = c.inner(prev if j < delay else cmd, d.qpos[7:], d.qvel[6:])
            mj.mj_step(m, d)
            angles = d.qpos[7:]
            outside = np.maximum(angles - hi, lo - angles)
            np.maximum(maximum, outside, out=maximum)
            if t >= 50:
                np.maximum(after_entry, outside, out=after_entry)
            peak = max(peak, float(np.max(abs(d.qvel[6:]) / models.p["speed"])))
            torque = max(torque, float(max(abs(d.actuator_force))))
            for contact in d.contact:
                if scene.floor not in contact.geom:
                    depth = max(depth, float(-contact.dist * 1000))
        if any(w.number for w in d.warning) or (phase != "RISE" and d.qpos[2] < 0.33):
            raise RuntimeError(f"Invalid simulation at {t}")
        prev = cmd
    if save:
        names = "qpos qvel applied root waist flags target mode frame cmd armed a".split()
        np.savez_compressed(save, **dict(zip(names, map(np.asarray, zip(*records)))))
    return dict(
        index=index,
        events=events,
        dance=dance,
        peak=peak,
        wrist_initial_deg=float(np.rad2deg(initial[wrist].max())),
        wrist_peak_deg=float(np.rad2deg(maximum[wrist].max())),
        wrist_after_entry_deg=float(np.rad2deg(after_entry[wrist].max())),
        wrist_target_deg=float(np.rad2deg(commanded[wrist].max())),
        joint_peak_deg=float(np.rad2deg(maximum.max())),
        joint_after_entry_deg=float(np.rad2deg(after_entry.max())),
        worst_joint=str(models.p["joints"][np.argmax(maximum)]) if maximum.max() else None,
        depth=depth,
        torque=torque,
        forward=float(np.mean(walked)) if walked else None,
        after=float(np.mean(second)) if second else None,
        stable=c.still,
        late=float(np.mean(late)) if late else None,
    )
