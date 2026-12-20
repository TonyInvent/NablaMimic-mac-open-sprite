"""Simulation only. Pass a live MuJoCo state from NablaMimic to the MacMimic Xbox actor."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

from .rise import FPS, N, Simulator, robot, smooth

DEFAULT_VELOCITY = Path.home() / "mac_mimic/policies/opensprite-velocity-100k"
NATIVE_BLEND = 2 * FPS
BLEND = FPS
SETTLE = 2 * FPS
READY_DEADLINE = BLEND + SETTLE + 2 * FPS


@dataclass(frozen=True)
class Pad:
    """Deadzone-filtered body velocity request and timestamp in simulation ticks."""

    tick: int
    held: bool = False
    velocity: tuple = (0.0, 0.0, 0.0)
    connected: bool = True
    stop: bool = False


class Remote:
    """A permission edge is valid only after a fresh, centered release in standby."""

    def __init__(self):
        self.command = np.zeros(3)
        self.released = self.enabled = self.stopped = False
        self.last = -1

    def update(self, tick, pad, ready):
        if pad is not None and pad.stop:
            self.stopped = True
        if self.stopped:
            raise RuntimeError("Operator stop, end this simulation")
        fresh = (
            pad is not None and pad.connected and self.last <= pad.tick <= tick and tick - pad.tick <= 5
        )
        request = np.zeros(3)
        if fresh:
            self.last = pad.tick
            request = np.asarray(pad.velocity, dtype=float)
            fresh = request.shape == (3,) and np.isfinite(request).all()
        if not ready or not fresh:
            self.released = self.enabled = False
        elif not pad.held:
            self.enabled = False
            self.released = not request.any()
        elif not self.enabled:
            self.enabled = self.released and not request.any()
            self.released = False
        target = (
            np.clip(request, [-0.50, -0.50, -0.70], [0.70, 0.50, 0.70]) if self.enabled else np.zeros(3)
        )
        rate = np.where(abs(target) > abs(self.command), 0.10, 0.175)
        rate[2] = 0.20
        self.command += np.clip(target - self.command, -rate / FPS, rate / FPS)
        return self.command.copy()


class Velocity:
    def __init__(self, sim, folder):
        cfg = json.loads((folder / "contract.json").read_text())
        actor = folder / "policy.onnx"
        expected = dict(
            iteration=100000,
            asset_revision=robot.source.ASSET_REVISION,
            control_profile_sha256=robot.source.CONTROL_PROFILE_SHA256,
            joint_names=list(robot.JOINT_NAMES),
            policy_onnx_sha256=hashlib.sha256(actor.read_bytes()).hexdigest(),
            history_order="term_major_oldest_to_newest",
            command_layout=["vx", "vy", "yaw_rate"],
            observation_order=[
                "joint_pos_relative",
                "joint_vel",
                "previous_raw_action",
                "root_local_gyro",
                "projected_gravity",
                "velocity_commands",
            ],
            policy_dt=1 / FPS,
            physics_dt=sim.m.opt.timestep,
            decimation=N,
            actor_observation_dim=993,
            action_dim=31,
            deployment_handoff_seconds=NATIVE_BLEND / FPS,
        )
        for field, value in expected.items():
            if cfg[field] != value:
                raise ValueError(f"Incompatible velocity policy field {field}")
        for key, value in dict(
            stiffness=sim.kp,
            damping=sim.kd,
            default_joint_pos=sim.q0,
            effort_limit=sim.effort,
            velocity_limit=sim.speed,
            action_offset=sim.q0,
            action_scale=np.full(31, 0.25),
        ).items():
            if not np.array_equal(value, cfg[key]):
                raise ValueError(f"Incompatible {key}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.pi = ort.InferenceSession(str(actor), opts, providers=["CPUExecutionProvider"])
        self.digest = cfg["policy_onnx_sha256"]
        self.q0 = sim.q0.astype("f")
        self.limit = cfg["maximum_absolute_action"]
        self.reset()

    def reset(self):
        self.history = None
        self.raw = np.zeros(31, dtype="f")

    def observe(self, q, v, gyro, gravity, cmd):
        # Native PolicyCore<10> packs frames within each observation term.
        row = np.concatenate((q.astype("f") - self.q0, v, self.raw, gyro, gravity)).astype("f")
        if self.history is None:
            self.history = np.tile(row, (10, 1))
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = row
        blocks = np.split(self.history, [31, 62, 93, 96], axis=1)
        x = np.concatenate([b.ravel() for b in blocks] + [cmd]).astype("f")
        if x.shape != (993,) or not np.isfinite(x).all():
            raise ValueError("Invalid velocity observation")
        return x[None]

    def target(self, *args):
        raw = self.pi.run(["actions"], {"obs": self.observe(*args)})[0][0]
        if raw.shape != (31,) or not np.isfinite(raw).all() or abs(raw).max() > self.limit:
            raise ValueError("Invalid velocity actor output")
        self.raw = raw
        return self.q0.astype(float) + 0.25 * raw


class HandoffSimulator(Simulator):
    """Observe the rise controller's final hold without changing its validated rollout."""

    def __init__(self, onnx, velocity=DEFAULT_VELOCITY):
        super().__init__(onnx)
        self.velocity = Velocity(self, velocity)
        self.live = None
        self.stable = 0

    def balanced(self, d):
        feet = {g for c in d.contact if self.floor in c.geom for g in c.geom if g != self.floor}
        return (
            super().upright(d)
            and feet == self.feet
            and np.linalg.norm(d.qvel[:3]) < 0.10
            and np.linalg.norm(d.qvel[3:6]) < 0.35
        )

    def upright(self, d):
        # The rise loop calls this at the end of every 20 ms standing tick.
        self.live = d
        self.stable = self.stable + 1 if self.balanced(d) else 0
        return super().upright(d)

    def stand(self, first, stress=None, challenge=False, save=None):
        self.live = None
        self.stable = 0
        r = self.run(first, steps=0, stress=stress, challenge=challenge, save=save)
        ok = (
            r["success"]
            and self.stable >= 20
            and np.isclose(self.live.time, (r["up"] + r["stayed"]) / FPS)
        )
        if not ok:
            self.live = None
        return r

    def transfer(self, d, r, requests, mode="target", stress=None, challenge=False):
        """Run until the simulation input stream ends. Remote silence is represented by None."""
        if (
            d is None
            or not r["success"]
            or self.stable < 20
            or not self.balanced(d)
            or not np.isclose(d.time, (r["up"] + r["stayed"]) / FPS)
        ):
            raise ValueError("No confirmed two-foot stand")
        prior = self.m.geom_friction[self.floor, 0]
        self.m.geom_friction[self.floor, 0] = r["friction"]
        try:
            return self._drive(d, r, requests, mode, stress, challenge)
        finally:
            self.m.geom_friction[self.floor, 0] = prior

    def _drive(self, d, r, requests, mode, stress, challenge):
        if mode not in ("target", "pose", "direct", "target2"):
            raise ValueError(mode)
        self.velocity.reset()
        remote = Remote()
        # Anchor at the last applied position target after the rise PD corrections.
        blend_ticks = BLEND if mode == "target" else NATIVE_BLEND
        previous = d.ctrl.copy()
        anchor = d.qpos[7:].copy() if mode == "pose" else previous.copy()
        delay = r["delay_ms"] // 2
        rng = np.random.default_rng([stress, 1]) if stress is not None else None
        sensor = Rotation.from_euler("xyz", r["sensor_bias_deg"], degrees=True).as_matrix()
        amp = 2 if challenge else 1
        trace = []
        speed = overlap = torque = peak_step = 0.0
        width = np.minimum(self.effort, 26.0) / self.kp
        damping = self.kd / self.kp
        stable = 0
        ready = False
        ready_tick = None
        status = "complete"
        for i, pad in enumerate(requests):
            if i >= BLEND + SETTLE and not ready:
                if stable >= 20:
                    ready = True
                    ready_tick = i
                elif i >= READY_DEADLINE:
                    status = "unsettled"
                    break
            cmd = remote.update(i, pad, ready)
            mj.mj_kinematics(self.m, d)
            pos, vel, gyro = d.qpos[7:], d.qvel[6:], d.qvel[3:6]
            gravity = -d.xmat[self.pelvis, 6:] @ sensor
            if rng is not None:
                pos = pos + rng.normal(0, amp * np.deg2rad(0.15), 31)
                vel = vel + rng.normal(0, amp * 0.03, 31)
                gyro = gyro + rng.normal(0, amp * 0.01, 3)
            target = self.velocity.target(pos, vel, gyro, gravity, cmd)
            w = 1.0 if mode == "direct" else smooth((i + 1) / blend_ticks)
            target = (1 - w) * anchor + w * target
            step = float(np.rad2deg(abs(target - previous).max()))
            if i < NATIVE_BLEND:
                peak_step = max(peak_step, step)
            for j in range(N):
                center = d.qpos[7:] + damping * d.qvel[6:]
                d.ctrl[:] = np.clip(previous if j < delay else target, center - width, center + width)
                mj.mj_step(self.m, d)
                speed = max(speed, float((abs(d.qvel[6:]) / self.speed).max()))
                torque = max(torque, float(abs(d.actuator_force).max()))
                for c in d.contact:
                    if self.floor not in c.geom:
                        overlap = max(overlap, -1000 * c.dist)
            previous = target
            if any(w.number for w in d.warning) or not np.isfinite(d.qpos).all():
                raise ValueError("Invalid simulation state")
            mj.mj_kinematics(self.m, d)
            rot = d.xmat[self.pelvis].reshape(3, 3)
            yaw = np.arctan2(rot[1, 0], rot[0, 0])
            c, s = np.cos(yaw), np.sin(yaw)
            vx, vy = d.qvel[:2]
            measured = [c * vx + s * vy, -s * vx + c * vy, (rot @ d.qvel[3:6])[2]]
            stable = stable + 1 if self.balanced(d) else 0
            trace.append((d.qpos.copy(), cmd, measured, remote.enabled, step, target))
            if d.qpos[2] < 0.33 or rot[2, 2] < 0.80:
                status = "balance_loss"
                break
        if not trace:
            raise ValueError("Empty simulation")
        result = dict(
            status=status,
            ready=ready,
            ready_tick=ready_tick,
            ticks=len(trace),
            peak_step_deg=peak_step,
            speed_ratio=speed,
            overlap_mm=overlap,
            torque_nm=torque,
            stable_ticks=stable,
        )
        return result, dict(
            zip(["q", "cmd", "measured", "enabled", "step_deg", "target"], map(np.asarray, zip(*trace)))
        )
