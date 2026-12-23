"""Device-independent, 50 Hz OpenSprite policy supervisor. No motor transport."""

from dataclasses import dataclass
import hashlib
import json
import numpy as np
import onnxruntime as ort

DIGESTS = {
    "rise.onnx": "66de6886222e05488aa39f33e97e0ec2c650335dc4785329894f9d1a3ce4efd8",
    "velocity.onnx": "4611dee34a73f066dd8d864a2c906050abfba8e88d4fea26f1b857a0b64b1db1",
    "dance.onnx": "fa43e4b574bdafdad0f505c38224b8af4c2c2468833d21bd2c3164f2a2b1c9be",
}

COMPACT_DIGESTS = {
    **DIGESTS,
    "rise.onnx": "a39f9785dd64c42734495774b5ada97ac8d1fb0539420404b30bb8cd9d61b3ff",
}

# Only a locally built candidate package contains these separate release pins.
try:
    from .candidate_pins import ACTORS as CANDIDATE, PROFILE as CANDIDATE_PROFILE
except ModuleNotFoundError as exc:
    if exc.name != __package__ + ".candidate_pins":
        raise
    CANDIDATE = CANDIDATE_PROFILE = None

HZ = 50
DANCE_FRAMES = 960
WRISTS = np.array([19, 20, 26, 27])


@dataclass(frozen=True)
class Pad:
    # Normalized forward, left and counterclockwise requests.
    axes: tuple = (0.0, 0.0, 0.0)
    lt: bool = False
    a: bool = False
    connected: bool = True
    stop: bool = False


@dataclass
class Feedback:
    q: np.ndarray
    dq: np.ndarray
    gyro: np.ndarray
    root: np.ndarray
    waist: np.ndarray
    supine: bool
    upright: bool
    stationary: bool
    hip_heel: float
    hip_elbow: float


def smooth(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def yaw(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def align(R, ref):
    j = np.argmax(np.minimum(np.linalg.norm(R[:2], axis=0), np.linalg.norm(ref[:2], axis=0)))
    return yaw(np.arctan2(ref[1, j], ref[0, j]) - np.arctan2(R[1, j], R[0, j]))


class Inputs:
    def __init__(self):
        self.cmd = np.zeros(3)
        self.reset()

    def reset(self):
        self.armed = self.release = self.a_up = False
        self.since = None
        self.last = None

    def update(self, now, pad, stationary):
        axes = np.asarray(pad.axes, float)
        if axes.shape != (3,) or not np.isfinite(axes).all() or abs(axes).max() > 1.001:
            raise ValueError("Invalid Xbox axes")
        if not pad.connected or (self.last is not None and not 0 < now - self.last <= 0.1):
            self.reset()
        self.last = now
        centered = abs(axes).max() <= 0.12
        if pad.connected:
            if not pad.lt:
                self.armed = False
                self.release = centered
            elif not self.armed:
                self.armed = self.release and centered
                self.release = False
        target = np.zeros(3)
        if self.armed:
            target = (
                np.sign(axes)
                * np.maximum(0, abs(axes) - 0.12)
                / 0.88
                * np.array([0.70 if axes[0] >= 0 else 0.50, 0.50, 0.70])
            )
        rate = np.where(abs(target) > abs(self.cmd), 0.10, 0.175)
        rate[2] = 0.20
        self.cmd += np.clip(target - self.cmd, -rate / HZ, rate / HZ)
        eligible = pad.connected and stationary and centered and not self.cmd.any()
        # A press begun during motion or held across a mode change cannot count.
        if not pad.a:
            self.a_up = pad.connected
            self.since = None
        elif not eligible:
            self.a_up = False
            self.since = None
        elif self.a_up:
            if self.since is None:
                self.since = now
            if now - self.since >= 2 - 1e-9:
                self.reset()
                return True
        return False


class Models:
    def __init__(self, path):
        manifest = json.loads((path / "manifest.json").read_text())
        actors = manifest["actors"]
        if CANDIDATE is not None:
            if actors != CANDIDATE or manifest["control_profile_sha256"] != CANDIDATE_PROFILE:
                raise ValueError("Unexpected candidate manifest")
        elif actors not in (DIGESTS, COMPACT_DIGESTS):
            raise ValueError("Unexpected model manifest")
        for file in [*DIGESTS, "profile.npz", "scene.mjb", "starts.npy"]:
            digest = actors[file] if file in DIGESTS else manifest["hashes"][file]
            if hashlib.sha256((path / file).read_bytes()).hexdigest() != digest:
                raise ValueError(file)
        with np.load(path / "profile.npz") as data:
            self.p = dict(data)
        self.limit_wrist_yaw = CANDIDATE is not None and manifest.get("adjustment") is not None
        if actors == COMPACT_DIGESTS:
            if int(self.p["entry"]) != 103368:
                raise ValueError("Unexpected rise entry")
            self.p["entry"] = 0
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.rise, self.walk, self.dance = [
            ort.InferenceSession(str(path / k), opts, providers=["CPUExecutionProvider"])
            for k in DIGESTS
        ]
        self.rise.run(
            None,
            dict(
                history=np.zeros((1, 10, 99), "f"),
                waist=np.eye(3, dtype="f")[None],
                frame=np.array([self.p["entry"]], np.int64),
            ),
        )
        self.walk.run(None, dict(obs=np.zeros((1, 993), "f")))
        self.dance.run(None, dict(history=np.zeros((1, 10, 105), "f"), frame=np.array([0], np.int64)))


class Controller:
    def __init__(self, models):
        self.models = models
        self.p = models.p
        self.q0 = self.p["q0"]
        self.pad = Inputs()
        self.mode = "RISE"
        self.t = self.still = self.up = self.streak = self.frame = 0
        self.gap = 0.1
        self.correction = self.elbow = 0.0
        self.last = None
        self.reset_history()

    def reset_history(self):
        self.h = None
        self.raw = np.zeros(31, "f")

    def history(self, obs):
        if self.h is None:
            self.h = np.tile(np.asarray(obs, "f"), (10, 1))
        else:
            self.h[:-1] = self.h[1:]
            self.h[-1] = obs
        return self.h

    def rise(self, s):
        t = self.t
        if t == 0:
            if not s.supine:
                raise RuntimeError("Supine placement required")
            self.initial = s.q.copy()
            self.rotation = align(s.root, self.p["ref"])
        if self.up:
            if not s.upright:
                raise RuntimeError("Lost standing support")
        else:
            self.streak = self.streak + 1 if t > 50 and s.upright else 0
            if self.streak >= 50:
                self.up = t
            elif t >= 400:
                raise RuntimeError("Rise timeout")
        frame = int(self.p["entry"]) + max(0, (self.up - 1 if self.up else t) - 50)
        h = self.history(np.r_[s.q - self.q0, 0.2 * s.dq, 0.5 * s.gyro, -s.root[2], self.raw])
        act, ctrl = self.models.rise.run(
            None,
            dict(
                history=h[None],
                waist=(self.rotation @ s.waist).astype("f")[None],
                frame=np.array([frame], np.int64),
            ),
        )
        self.raw = act[0]
        cmd = ctrl[0].astype(float)
        if not self.up:
            w = smooth((t + 1) / 50)
            cmd = self.initial * (1 - w) + w * cmd + self.p["delta"][t]
            if 200 <= t < 270:
                self.elbow = max(0.92 * self.elbow, 0.2 * smooth(1 - s.hip_elbow / 0.022))
                cmd[21] += self.elbow * smooth((270 - t) / 8)
            if 70 <= t < 140:
                speed = min(0.022, max(0.0, self.gap - s.hip_heel)) if self.gap < 0.1 else 0.0
                self.gap = s.hip_heel
                self.correction = max(
                    smooth((0.008 - self.gap + 2.5 * speed) / 0.020), 0.76 * self.correction
                )
                c = self.correction * smooth((140 - t) / 12)
                cmd[3] -= 0.115 * c
                cmd[0] -= 0.042 * c
        lo, hi = self.p["ranges"][WRISTS].T
        margin = np.deg2rad(self.p["gains"][5])
        cmd[WRISTS] = np.clip(cmd[WRISTS] * self.p["gains"][4], lo + margin, hi - margin)
        if getattr(self.models, "limit_wrist_yaw", False):
            # Settling before the first tick can put yaw just outside its nominal range.
            yaw_ids = [18, 25]
            cmd[yaw_ids] = np.clip(cmd[yaw_ids], *self.p["ranges"][yaw_ids].T)
        return cmd

    def velocity(self, s):
        h = self.history(
            np.r_[s.q.astype("f") - self.q0.astype("f"), s.dq, self.raw, s.gyro, -s.root[2]]
        )
        x = np.concatenate(
            [a.ravel() for a in np.split(h, [31, 62, 93, 96], axis=1)] + [self.pad.cmd]
        ).astype("f")
        self.raw = self.models.walk.run(["action"], dict(obs=x[None]))[0][0]
        return self.q0 + 0.25 * self.raw

    def dance(self, s):
        if self.frame == 0:
            self.direction = yaw(np.arctan2(s.root[1, 0], s.root[0, 0]))
        R = self.direction.T @ s.root
        h = self.history(np.r_[s.q - self.q0, s.dq, s.gyro, -R[2], self.raw, R.T[:, :2].ravel()])
        self.raw = self.models.dance.run(
            ["action"], dict(history=h[None], frame=np.array([self.frame], np.int64))
        )[0][0]
        self.frame += 1
        return self.q0 + 0.25 * self.raw

    def begin_transfer(self, applied, duration):
        self.mode = "TRANSFER"
        self.anchor = applied.copy()
        self.start = self.t
        self.duration = duration
        self.pad = Inputs()
        self.reset_history()
        self.still = 0

    def step(self, now, s, pad, applied):
        try:
            if self.mode == "FAULT" or pad.stop:
                raise RuntimeError("Stop latched")
            if not np.isfinite(now) or self.last is not None and not 0 < now - self.last <= 0.1:
                raise RuntimeError("Feedback clock discontinuity")
            self.last = now
            for a, shape in [
                (s.root, (3, 3)),
                (s.waist, (3, 3)),
                (s.q, (31,)),
                (s.dq, (31,)),
                (s.gyro, (3,)),
                (applied, (31,)),
            ]:
                if a.shape != shape or not np.isfinite(a).all():
                    raise ValueError("Invalid feedback")
            if not np.isfinite([s.hip_elbow, s.hip_heel]).all():
                raise ValueError("Invalid clearances")
            self.still = self.still + 1 if s.upright and s.stationary else 0
            if self.mode == "RISE" and self.up and self.t >= self.up + 150:
                if self.still >= 20:
                    self.begin_transfer(applied, 50)
                elif self.t >= self.up + 250:
                    raise RuntimeError("Unstable stand")
            if self.mode == "DANCE" and self.frame == DANCE_FRAMES:
                self.begin_transfer(applied, 10)
            if self.mode != "RISE" and s.root[2, 2] < 0.80:
                raise RuntimeError("Lost balance")
            if self.mode == "TRANSFER" and self.t - self.start >= self.duration + 100:
                if self.still >= 20:
                    self.mode = "VELOCITY"
                elif self.t - self.start >= self.duration + 200:
                    raise RuntimeError("Unstable transition")
            if self.mode == "VELOCITY" and self.pad.update(now, pad, self.still >= 20):
                self.anchor = applied.copy()
                self.mode = "DANCE"
                self.frame = 0
                self.reset_history()
            if self.mode == "RISE":
                cmd = self.rise(s)
            elif self.mode == "DANCE":
                w = smooth((self.frame + 1) / 10)
                cmd = (1 - w) * self.anchor + w * self.dance(s)
            else:
                cmd = self.velocity(s)
                if self.mode == "TRANSFER":
                    w = smooth((self.t - self.start + 1) / self.duration)
                    cmd = (1 - w) * self.anchor + w * cmd
            if not np.isfinite(cmd).all() or not np.isfinite(self.raw).all() or abs(self.raw).max() > 20:
                raise RuntimeError("Invalid action")
            self.t += 1
            return cmd
        except Exception:
            self.mode = "FAULT"
            raise

    def inner(self, cmd, q, dq):
        p = self.p
        center = q + p["kd"] / p["kp"] * dq
        width = np.minimum(26.0, p["effort"]) / p["kp"]
        if self.mode == "RISE":
            cmd = cmd.copy()
            k, d, w, b, _, _, brake = p["gains"]
            for j, gain, damp in [(13, k, d), (WRISTS, w, b)]:
                cmd[j] = q[j] + gain * (cmd[j] - q[j]) + (1 - damp) * p["kd"][j] / p["kp"][j] * dq[j]
            for j, limit in ((9, 6.2), (8, 8.1)):
                if abs(dq[j]) > limit:
                    cmd[j] = np.clip(cmd[j], center[j] - width[j], center[j] + width[j]) - np.clip(
                        (dq[j] - np.sign(dq[j]) * limit) * brake, -0.29, 0.29
                    )
        return np.clip(cmd, center - width, center + width)
