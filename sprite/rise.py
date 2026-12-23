"""Simulate a supine start, a verified stand and a dance with the LAFAN1 ONNX actor."""

from pathlib import Path
from dataclasses import dataclass, replace
from collections import Counter
import json
import hashlib
import numpy as np
import mujoco as mj
import onnxruntime as ort
from scipy.spatial.transform import Rotation
from .assets import robot, scene

ENTRY = 103368
FPS = 50
N = 10


def smooth(x):
    w = min(1.0, max(0.0, x))
    return w * w * (3 - 2 * w)


def heading(q):
    rot = Rotation.from_quat(q[3:7], scalar_first=True)
    return rot.as_matrix()


def align(q, ref):
    a, b = heading(ref), heading(q)
    j = np.argmax(np.minimum(np.linalg.norm(a[:2], axis=0), np.linalg.norm(b[:2], axis=0)))
    angle = np.arctan2(a[1, j], a[0, j]) - np.arctan2(b[1, j], b[0, j])
    return Rotation.from_euler("z", angle).as_matrix()


@dataclass(frozen=True)
class Profile:
    hip: float = 0.0
    knee: float = 0.0
    other: float = 0.0
    right: float = 0.0
    left: float = 0.0
    slow: float = 0.0
    roll: float = 0.0
    limit: float = 1.0
    yaw: float = 0.0
    brake: float = 0.0
    clearance: float = 0.0
    wrist_pitch: float = 0.0
    elbow: float = 0.0
    waist_gain: float = 1.0
    waist_damping: float = 1.0
    wrist_gain: float = 1.0
    wrist_damping: float = 1.0
    wrist_target: float = 1.0
    wrist_margin: float = 0.0
    palm_pitch: float = 0.0
    palm_roll: float = 0.0
    arm_yaw: float = 0.0
    arm_roll: float = 0.0
    arm_elbow: float = 0.0
    forearm: float = 0.0
    rise_reach: float = 0.0
    dance_clearance: float = 0.0
    dance_release: int = 285
    anticipate: float = 0.0
    lead: float = 0.0
    pass_clearance: float = 0.0
    settle_clearance: float = 0.0
    clip: str = "dance2_subject1"
    dance: int = 180
    blend: int = 60


PREVIOUS_A = Profile(
    hip=12,
    knee=13,
    other=8,
    right=22,
    left=15,
    slow=15,
    roll=5,
    limit=0.65,
    yaw=6,
    brake=0.1,
    clearance=4,
    wrist_pitch=-35,
    elbow=22,
)


# Selected on rise trials. Gains scale the existing position and damping terms.
WRIST_TUNED = replace(
    PREVIOUS_A,
    waist_gain=0.26269,
    waist_damping=0.65258,
    wrist_gain=0.04609,
    wrist_damping=0.1952,
    wrist_target=0.78009,
    wrist_margin=3.0,
    palm_pitch=8.79917,
    dance_clearance=5.5,
    anticipate=1.0,
    palm_roll=-57.15138,
    arm_yaw=-1.73669,
    arm_roll=9.70245,
    arm_elbow=11.45445,
    forearm=12.08781,
    rise_reach=-7.08916,
)


# A short leg target extrapolation and two smooth changes of stance width
# around the step into and out of the crossover. Only active during dance.
TUNED = replace(WRIST_TUNED, lead=0.08, pass_clearance=1.6, settle_clearance=1.6)


def offsets(p):
    """Phase-local adjustments in degrees, with smooth entry and exit."""
    delta = np.zeros((401, 31))

    def pulse(j, value, a, b, c, d):
        for t in range(len(delta)):
            delta[t, j] += np.deg2rad(value) * smooth((t - a) / (b - a)) * smooth((d - t) / (d - c))

    pulse(0, -p.hip, 55, 75, 113, 134)
    pulse(3, -p.knee, 55, 75, 113, 134)
    pulse(3, -p.clearance, 91, 104, 112, 125)
    pulse(6, -p.other, 55, 75, 113, 134)
    pulse(2, p.yaw, 103, 119, 128, 144)
    pulse(21, p.right, 185, 204, 251, 265)
    pulse(22, -p.roll, 185, 204, 251, 265)
    pulse(14, -p.left, 244, 258, 272, 288)
    pulse(14, p.slow, 119, 134, 134, 153)
    pulse(26, p.wrist_pitch, 155, 175, 213, 225)
    pulse(24, p.elbow, 177, 207, 231, 243)
    # Prepare the left palm before it carries weight, then ease into support.
    pulse(19, p.palm_pitch, 90, 115, 147, 165)
    pulse(20, p.palm_roll, 90, 120, 151, 170)
    pulse(16, p.arm_yaw, 115, 141, 165, 188)
    pulse(15, p.arm_roll, 122, 141, 164, 186)
    pulse(17, p.arm_elbow, 114, 140, 159, 186)
    pulse(18, p.forearm, 102, 133, 167, 203)
    pulse(14, p.rise_reach, 132, 148, 159, 183)
    return delta


class Simulator:
    def __init__(self, path, expected_update=1500):
        spec = json.loads((path / "contract.json").read_text())
        for name, key in [("actor.onnx", "sha256"), ("reference.npz", "reference_sha256")]:
            if hashlib.sha256((path / name).read_bytes()).hexdigest() != spec["onnx"][key]:
                raise ValueError(name)
        if (
            spec["robot"]["asset_revision"] != robot.source.ASSET_REVISION
            or spec["robot"]["control_profile_sha256"] != robot.source.CONTROL_PROFILE_SHA256
            or spec["robot"]["joint_names"] != list(robot.JOINT_NAMES)
            or spec["provenance"]["update"] != expected_update
        ):
            raise ValueError(f"Expected the OpenSprite LAFAN1 update {expected_update} export")
        with np.load(path / "reference.npz") as z:
            self.refs = z["qpos"]
        self.clips = spec["clips"]
        clip = self.clips["fallAndGetUp2_subject2"]
        if ENTRY < clip["start"] or ENTRY + 350 > clip["start"] + clip["steps"]:
            raise ValueError("Unexpected entry index")
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 1
        self.pi = ort.InferenceSession(str(path / "actor.onnx"), opt, providers=["CPUExecutionProvider"])
        m = self.m = scene.build_model(visual=False)
        self.pelvis = m.body("robot/pelvis_link").id
        self.waist = m.body("robot/waist_yaw_link").id
        self.floor = m.geom("terrain").id
        self.feet = {m.geom("robot/" + x + "_foot_collision").id for x in ["left", "right"]}
        self.names = [m.body(i).name.removeprefix("robot/").removesuffix("_link") for i in m.geom_bodyid]
        self.hip_geom = m.geom("robot/right_hip_yaw_link_primitive_collision").id
        self.elbow_geom = m.geom("robot/right_elbow_link_primitive_collision").id
        self.clearance_pairs = [
            (self.names.index(a), self.names.index(b))
            for a, b in [
                ("right_hip_yaw", "left_ankle_roll"),
                ("right_hip_roll", "right_wrist_yaw"),
                ("left_knee", "right_knee"),
                ("right_knee", "left_ankle_roll"),
                ("left_ankle_roll", "right_ankle_roll"),
            ]
        ]
        self.head = {i for i, n in enumerate(self.names) if n.startswith("head")}
        self.q0 = robot.default_joint_pos()
        self.speed = np.array([robot.motor_of(n)[1] for n in robot.JOINT_NAMES])
        self.effort = m.actuator_forcerange[:, 1]
        self.kp = m.actuator_gainprm[:, 0]
        self.kd = -m.actuator_biasprm[:, 2]
        assert m.nu == 31 and robot.DECIMATION == N and m.opt.timestep == 0.002
        assert np.all(m.actuator_gear[:, 0] == 1) and list(m.actuator_trnid[:, 0]) == list(range(1, 32))

    def upright(self, d):
        if d.qpos[2] <= 0.38 or 1 - 2 * (d.qpos[4:6] @ d.qpos[4:6]) <= 0.90:
            return False
        contacts = {g for c in d.contact if self.floor in c.geom for g in c.geom if g != self.floor}
        return bool(contacts) and contacts <= self.feet

    def run(self, first, p=TUNED, steps=750, hold=150, save=None, stress=None, challenge=False):
        """Run one continuous trajectory. The optional stress seed affects policy inputs and transport."""
        floor_friction = self.m.geom_friction[self.floor, 0]
        try:
            return self._rollout(first, p, steps, hold, save, stress, challenge)
        finally:
            self.m.geom_friction[self.floor, 0] = floor_friction

    def _rollout(self, first, p, steps, hold, save, stress, challenge):
        m, refs = self.m, self.refs
        d = mj.MjData(m)
        d.qpos[:] = first
        h = np.zeros((1, 10, 99), "f")
        a = np.zeros(31, "f")
        R = align(first, refs[ENTRY])
        rng = np.random.default_rng(stress) if stress is not None else None
        if challenge and rng is None:
            raise ValueError("The extended disturbance test requires a seed")
        if rng:
            m.geom_friction[self.floor, 0] = (
                rng.uniform(0.8, 1.25) if challenge else rng.uniform(0.85, 1.15)
            )
        delay = int(rng.integers(2, 6) if challenge else rng.integers(0, 3)) if rng else 0
        noise_scale = 2 if challenge else 1
        if challenge:
            bias = rng.uniform(-0.5, 0.5, 3)
            sensor = Rotation.from_euler("xyz", bias, degrees=True).as_matrix()
        previous = first[7:].copy()
        width = np.minimum(self.effort, 40 * p.limit) / self.kp
        delta = offsets(p)
        dance = self.clips[p.clip]["start"] + p.dance
        assert 0 <= p.dance and p.dance + steps <= self.clips[p.clip]["steps"]
        T = 400 + hold + (p.blend + steps if steps else 0)
        q = np.empty((T + 1, 38))
        q[0] = first
        vel = np.zeros((T * N, 31))
        tor = np.zeros_like(vel)
        depth = np.zeros(T * N)
        load = np.zeros(T * N)
        pairs = {}
        wrench = np.zeros(6)
        ctrl = np.empty((T, 31))
        max_angle = np.zeros(31)
        # Wrist pitch and roll have 0.03 Nm drives. Yaw uses a different motor.
        wrist = np.array([19, 20, 26, 27])
        change_wrist = (p.wrist_gain, p.wrist_damping, p.wrist_target, p.wrist_margin) != (
            1.0,
            1.0,
            1.0,
            0.0,
        )
        change_waist = (p.waist_gain, p.waist_damping) != (1.0, 1.0)
        margin = np.deg2rad(p.wrist_margin)
        wrist_bound = m.jnt_range[1 + wrist, 1] - margin
        wrist_d = self.kd[wrist] / self.kp[wrist] * (1 - p.wrist_damping)
        wrist_min = m.jnt_range[1 + wrist, 0] + margin
        excursions = np.zeros((T * N, 31))
        corrections = 0
        clearance_bias = 0.0
        gaps = [0.10] * len(self.clearance_pairs)
        response = [0.0] * len(gaps)
        interventions = [0] * len(gaps)

        def approaching(index, lower, upper):
            # Predict clearance 50 ms ahead from the last two measured gaps.
            g, h = self.clearance_pairs[index]
            gap = mj.mj_geomDistance(m, d, g, h, 0.10, None)
            closing = min(0.022, max(0.0, gaps[index] - gap)) if gaps[index] < 0.10 else 0.0
            gaps[index] = gap
            future = gap - 2.5 * closing
            intensity = smooth((upper - future) / (upper - lower))
            if intensity > 0:
                interventions[index] += 1
            response[index] = max(intensity, 0.76 * response[index])
            return p.anticipate * response[index]

        streak = up = stayed = done = 0
        success = False
        error = []
        last_raw = None
        for t in range(T):
            mj.mj_kinematics(m, d)
            obs = np.r_[
                d.qpos[7:] - self.q0, 0.2 * d.qvel[6:], 0.5 * d.qvel[3:6], -d.xmat[self.pelvis, 6:], a
            ]
            if rng:
                if challenge:
                    obs[65:68] = obs[65:68] @ sensor
                obs[:31] += rng.normal(0, np.deg2rad(0.15) * noise_scale, 31)
                obs[31:62] += 0.2 * rng.normal(0, 0.03 * noise_scale, 31)
                obs[62:65] += 0.5 * rng.normal(0, 0.01 * noise_scale, 3)
            if not t:
                h[:] = obs
            else:
                h[:, :-1] = h[:, 1:]
                h[:, -1] = obs
            k = t - up - hold if up else -1
            if k == 0:
                R = align(d.qpos, refs[dance])
                start = ctrl[t - 1].copy()
            if k >= 0:
                frame = dance + max(0, k - p.blend)
            else:
                frame = ENTRY + max(0, (up - 1 if up else t) - 50)
            waist = (R @ d.xmat[self.waist].reshape(3, 3)).astype("f")
            if challenge:
                waist = (waist @ sensor).astype("f")
            action, target = self.pi.run(
                None, dict(history=h, waist=waist[None], frame=np.array([frame], np.int64))
            )
            a = action[0]
            command = target[0].astype(float)
            if k >= 0:
                if k < p.blend:
                    w = smooth((k + 1) / p.blend)
                    command = (1 - w) * start + w * command
            elif not up:
                w = smooth((t + 1) / 50)
                command = first[7:] * (1 - w) + w * command + delta[t]
            if p.right and 200 <= t < 270 and not up:
                # Keep the elbow clear while transferring weight off the supporting arm.
                # Geom transforms are from the preceding 2 ms physics step.
                gap = mj.mj_geomDistance(m, d, self.hip_geom, self.elbow_geom, 0.022, None)
                if gap < 0.022:
                    corrections += 1
                clearance_bias = max(0.92 * clearance_bias, 0.20 * smooth(1 - gap / 0.022))
                command[21] += clearance_bias * smooth((270 - t) / 8)
            if k >= p.blend and p.dance_clearance:
                # Separate the feet during the crossing step in dance2_subject1.
                step = k - p.blend
                spread = (
                    np.deg2rad(p.dance_clearance)
                    * smooth((step - 155) / 30)
                    * smooth((p.dance_release - step) / 25)
                )
                command[1] += spread
                command[7] -= spread
            if p.anticipate:
                if not up and 70 <= t < 140:
                    # Fold the left leg less when its heel approaches the opposite hip.
                    c = approaching(0, -0.012, 0.008) * smooth((140 - t) / 12)
                    command[3] -= 0.115 * c
                    command[0] -= 0.042 * c
                if k >= p.blend:
                    # Open the right shoulder and separate the legs before a crossing step.
                    command[22] -= 0.045 * approaching(1, -0.004, 0.009)
                    leg = max(approaching(2, -0.012, 0.009), approaching(3, -0.012, 0.009))
                    command[1] += 0.105 * leg
                    command[7] -= 0.105 * leg
                    feet = approaching(4, -0.02, 0.004)
                    command[3] += 0.055 * feet
                    command[9] += 0.055 * feet
            if change_wrist:
                command[wrist] = np.clip(command[wrist] * p.wrist_target, wrist_min, wrist_bound)
            if k >= p.blend and (p.pass_clearance or p.settle_clearance):
                step = k - p.blend
                opening = p.pass_clearance * smooth((step - 53) / 23) * smooth((132 - step) / 20)
                opening += p.settle_clearance * smooth((step - 251) / 22) * smooth((347 - step) / 44)
                command[1] += np.deg2rad(opening)
                command[7] -= np.deg2rad(opening)
            if p.lead and k >= p.blend:
                raw = command.copy()
                if last_raw is not None:
                    command[:12] += np.clip(p.lead * (raw[:12] - last_raw[:12]), -0.055, 0.055)
                last_raw = raw
            ctrl[t] = command  # Before delay and inner-loop feedback.
            d.ctrl[:] = command
            for j in range(N):
                i = N * t + j
                sent = previous if j < delay else command
                if p.limit < 1.0:
                    # Convert the PD torque bound into a position-target interval at each physics step.
                    center = d.qpos[7:] + self.kd / self.kp * d.qvel[6:]
                    d.ctrl[:] = np.clip(sent, center - width, center + width)
                    # Reconstruct the position command for scaled PD gains. Retain the original
                    # motor force ranges, so saturation is measured against unchanged limits.
                    if change_waist:
                        x = d.qpos[7 + 13]
                        u = (
                            x
                            + p.waist_gain * (sent[13] - x)
                            + (1 - p.waist_damping) * self.kd[13] / self.kp[13] * d.qvel[6 + 13]
                        )
                        d.ctrl[13] = min(center[13] + width[13], max(center[13] - width[13], u))
                    if change_wrist:
                        x = d.qpos[7:][wrist]
                        u = x + p.wrist_gain * (sent[wrist] - x) + wrist_d * d.qvel[6:][wrist]
                        d.ctrl[wrist] = np.clip(
                            u, center[wrist] - width[wrist], center[wrist] + width[wrist]
                        )
                    # Add local damping during fast right knee flexion and hip rotation.
                    for joint, threshold in ((9, 6.2), (8, 8.1)):
                        v = d.qvel[6 + joint]
                        if p.brake and abs(v) > threshold:
                            change = (v - np.sign(v) * threshold) * p.brake
                            target_j = d.ctrl[joint] - np.clip(change, -0.29, 0.29)
                            d.ctrl[joint] = np.clip(
                                target_j, center[joint] - width[joint], center[joint] + width[joint]
                            )
                else:
                    d.ctrl[:] = sent
                mj.mj_step(m, d)
                excursions[i] = np.maximum(
                    m.jnt_range[1:, 0] - d.qpos[7:], d.qpos[7:] - m.jnt_range[1:, 1]
                )
                max_angle = np.maximum(max_angle, excursions[i])
                vel[i] = abs(d.qvel[6:])
                tor[i] = abs(d.actuator_force)
                for ci, c in enumerate(d.contact):
                    g, b = c.geom
                    if g == self.floor or b == self.floor:
                        if g in self.head or b in self.head:
                            mj.mj_contactForce(m, d, ci, wrench)
                            load[i] += max(0.0, wrench[0])
                    elif -c.dist > depth[i]:
                        depth[i] = -c.dist
                        pairs[i] = (g, b)
            previous = command
            q[t + 1] = d.qpos
            if not up:
                streak = streak + 1 if t >= 50 and self.upright(d) else 0
                if streak == 50:
                    up = t + 1
                if not up and t == 399:
                    break
            elif k < 0:
                if not self.upright(d):
                    break
                stayed += 1
                if stayed == hold and not steps:
                    success = True
                    break
            elif k < p.blend:
                if not self.upright(d):
                    break
            else:
                ref = refs[frame + 1]
                tilt = abs(d.qpos[4:6] @ d.qpos[4:6] - ref[4:6] @ ref[4:6]) * 2
                if abs(d.qpos[2] - ref[2]) > 0.25 or tilt > 0.8:
                    break
                error.append(np.abs(d.qpos[7:] - ref[7:]).mean())
                done += 1
                if done == steps:
                    success = True
                    break
        total = t + 1
        if any(w.number for w in d.warning) or not np.isfinite(q[: total + 1]).all():
            raise ValueError("Invalid simulation")
        if save:
            np.savez_compressed(
                save,
                q=q[: total + 1],
                excess=excursions[: total * N],
                vel=vel[: total * N],
                tor=tor[: total * N],
                depth=depth[: total * N],
                load=load[: total * N],
                ctrl=ctrl[:total],
                up=up,
                hold=hold,
                blend=p.blend,
                done=done,
                dance=dance,
            )

        def stats(a, b):
            sl = slice(a * N, b * N)
            speed = vel[sl] / self.speed
            idx = speed.argmax()
            i = int(depth[sl].argmax()) + a * N
            main = self.effort >= 5
            waist_tau = tor[sl, 13]
            wrist_tau = tor[sl][:, wrist]
            hits = waist_tau >= 0.999 * self.effort[13]
            transitions = np.flatnonzero(np.diff(np.r_[False, hits, False]))
            return dict(
                waist_sat_ms=int(hits.sum()) * 2,
                waist_long_ms=int(np.diff(transitions)[::2].max(initial=0)) * 2,
                waist_rms=float(np.sqrt(np.mean(waist_tau**2))),
                wrist_sat_pct=float(100 * (wrist_tau >= 0.999 * self.effort[wrist]).mean()),
                wrist_excess_deg=float(np.rad2deg(excursions[sl][:, wrist].max(initial=0))),
                wrist_deg_ms=float(np.rad2deg(excursions[sl][:, wrist].clip(min=0)).sum() * 2),
                wrist_any_ms=int(np.any(excursions[sl][:, wrist] > 0, axis=1).sum()) * 2,
                wrist_time_ms=int(np.any(excursions[sl][:, wrist] > np.deg2rad(1), axis=1).sum()) * 2,
                mm=depth[i] * 1000,
                ms=np.count_nonzero(depth[sl] > 0) * 2,
                pair="/".join(self.names[g] for g in pairs.get(i, ())),
                peak_s=i / 500,
                head=load[sl].max(),
                speed=speed.max(),
                fast=int(idx % 31),
                vmax=vel[sl].max(),
                torque=tor[sl].max(),
                sat=100 * (tor[sl, main] >= 0.999 * self.effort[main]).mean(),
                power=(tor[sl] * vel[sl]).sum(1).mean(),
            )

        r = dict(success=success, up=up, stayed=stayed, done=done, **stats(0, up or total))
        r.update(
            corrections=corrections,
            interventions=interventions,
            sensor_bias_deg=bias.tolist() if challenge else [0.0, 0.0, 0.0],
            friction=float(m.geom_friction[self.floor, 0]),
            delay_ms=delay * 2,
            peak_joint_excess_deg=float(np.rad2deg(max_angle.max())),
            peak_joint=robot.JOINT_NAMES[max_angle.argmax()],
            max_angle_deg=np.rad2deg(max_angle).tolist(),
        )
        if up and total > up:
            r["post"] = stats(up, total)
        if error:
            r["mae"] = np.rad2deg(np.mean(error))
        return r


def generate(sim, rng):
    """Sample a supine placement, settle passively and check limb clearance."""
    m, terrain, waist = sim.m, sim.floor, sim.waist
    d = mj.MjData(m)
    d.qpos[:3] = 0
    R = (
        Rotation.from_euler("z", rng.uniform(-np.pi, np.pi))
        * Rotation.from_euler("y", -np.pi / 2)
        * Rotation.from_rotvec(rng.uniform(-0.07, 0.07, 3))
    )
    d.qpos[3:7] = R.as_quat(scalar_first=True)
    j = np.zeros(31)
    j[12:14] = rng.uniform(-5, 5, 2)
    j[28:] = rng.uniform(-8, 8, 3)
    for leg, arm, sign in [(0, 14, 1), (6, 21, -1)]:
        j[leg : leg + 6] = sign * rng.uniform([-12, 3, -10, 0, -7, -6], [3, 19, 10, 23, 8, 6])
        j[arm : arm + 7] = sign * rng.uniform([-10, 18, -20, -35, -10, -8, -8], [8, 65, 20, 0, 10, 8, 8])
    d.qpos[7:] = np.deg2rad(j)
    mj.mj_forward(m, d)
    d.qpos[2] += 0.002 - min(c.dist for c in d.contact if terrain in c.geom)
    flags = m.opt.disableflags
    passive = mj.MjData(m)
    passive.qpos[:] = d.qpos
    try:
        m.opt.disableflags = flags | int(mj.mjtDisableBit.mjDSBL_ACTUATION)
        mj.mj_step(m, passive, nstep=750)
    finally:
        m.opt.disableflags = flags
    q = passive.qpos.copy()
    d.qpos[:] = q
    mj.mj_forward(m, d)
    # Check placement after passive settling. Lateral distances use the torso frame.
    if d.xmat[waist, 6] < np.cos(np.deg2rad(15)):
        return "tilted", None
    if any(terrain not in c.geom and c.dist < 0 for c in d.contact):
        return "self contact", None
    if not any(terrain in c.geom for c in d.contact):
        return "air", None

    def loc(k):
        return d.xmat[waist].reshape(3, 3).T @ (d.body("robot/" + k).xpos - d.xpos[waist])

    info = {}
    for side, sign in [("left", 1), ("right", -1)]:
        wrist = loc(side + "_wrist_roll_link")
        elbow = loc(side + "_elbow_link")
        foot = loc(side + "_ankle_roll_link")
        shoulder = loc(side + "_shoulder_roll_link")
        if min(wrist[1] * sign, elbow[1] * sign) < 0.16:
            return "arm inside", None
        if foot[1] * sign < 0.075:
            return "leg inside", None
        v = wrist - shoulder
        info[side + "_arm_deg"] = float(np.rad2deg(np.arctan2(sign * v[1], -v[2])))
    info["ankle_gap_m"] = float(loc("left_ankle_roll_link")[1] - loc("right_ankle_roll_link")[1])
    return q, info


def sample_starts(sim, seed, count):
    rng = np.random.default_rng(seed)
    skipped = Counter()
    poses = []
    for _ in range(count * 50):
        q, info = generate(sim, rng)
        if info is None:
            skipped[q] += 1
        else:
            poses.append(q)
        if len(poses) == count:
            return np.stack(poses), dict(skipped)
    raise RuntimeError("Too few valid placements")


def init_worker(path):
    global sim
    sim = Simulator(path)


def run_trial(item):
    idx, first, profile, steps, save, stress = item
    return dict(sample=idx, **sim.run(first, profile, steps=steps, save=save, stress=stress))


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    from dataclasses import asdict

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("onnx", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, default=41518)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--stress", action="store_true")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--baseline", action="store_true", help="Unadjusted A")
    mode.add_argument("--previous", action="store_true", help="A before wrist and waist tuning")
    mode.add_argument("--wrist-only", action="store_true", help="Before the final dance refinements")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    starts, rejected = sample_starts(Simulator(args.onnx), args.seed, args.count)
    np.save(args.out / "starts.npy", starts)
    profile = TUNED
    if args.baseline:
        profile = Profile()
    elif args.previous:
        profile = PREVIOUS_A
    elif args.wrist_only:
        profile = WRIST_TUNED
    demo = min(27, args.count - 1)
    items = [
        (
            i,
            q,
            profile,
            750,
            args.out / "demo.npz" if i == demo else None,
            args.seed * 10000 + i if args.stress else None,
        )
        for i, q in enumerate(starts)
    ]
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(args.onnx,)) as pool:
        for row in pool.map(run_trial, items):
            rows.append(row)
            if len(rows) % 20 == 0:
                print(len(rows), "of", args.count, flush=True)
    result = dict(
        seed=args.seed,
        rejected=rejected,
        stress=args.stress,
        profile=asdict(profile),
        demo=demo,
        steps=750,
        rows=rows,
    )
    (args.out / "trials.json").write_text(
        json.dumps(result, indent=2, allow_nan=False, default=lambda x: x.item()) + "\n"
    )
    print("Complete", sum(r["success"] for r in rows), "of", len(rows))


if __name__ == "__main__":
    main()
