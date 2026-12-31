"""Read-only adapter between the calibrated Sprite feedback format and native motion."""
import csv
import ctypes as ct
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
MODES = ("RISE", "TRANSFER", "VELOCITY", "DANCE")
SHADOW_MODES = MODES + ("STANDING_CHECK",)
SUMS = "ab552a376c21d3e84b23cfbc3dab327b3742c2cb4a666e225fe14ab233e4934a"
V2_SUMS = "f278087b53b3f32303894fab43f47c294e3bddde86000d3d444fd0b722f5a7a3"
V2_PROFILE = "157750910aa8da7698b1b6818bd51efc48338a8db2302350ddda800cad14d2fa"
V211_SUMS = "7ab3f8ac56120ff1676f7edbd73825f53607e8cf27a9a22ace9262ef95a055bd"
LANDING_SUMS = "6bbe85ede07da3af42af3709528436315b96343178b1fd4c416baf4e6cfb0a1a"
MAC_WALK_SUMS = "3931acbb04581a6460ea836afbeb991f1ce37ccf1029b08354d7ac756e1595fb"
TOE_SUMS = "10912c96ecbc5c73853c6eff0ed746bbf76dcc9b3b92ef5bdf897404a1d537a3"
V211_PROFILE = "2a47b90fc6aaf3f0f7fd2a59e7bd87b0d09dd818a08d52a39cb3d17132ee79bc"
RECOVERY09 = "4395aa42e5bcae1a94ad404c09c5fa98cb1852b945cb3192d868f62cef7cde96"
TABLES = {
    "motors": "75815d68c9137478a9ddb107a1994ed09fce6a8b3d9b455d81e827b0919cb39c",
    "joints": "604c8bd60cb3cc5292b4a8b0a6943fb47643f22036968ed7cd9dc9a72a89f4de",
    "kinematics": "9b47255137997ae1f0da2845be8b8548dae537c1658741469ffe9d3c6ab38cc9",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(path, digest):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"Checksum mismatch {path}")


def load_table(name):
    path = HERE / "hardware" / (name + ".tsv")
    verify(path, TABLES[name])
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


class Config:
    def __init__(self, release):
        self.release = Path(release).resolve()
        self.bundle = self.release / "bundle"
        sums = self.release / "SHA256SUMS"
        content = sums.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        require(digest in (SUMS, V2_SUMS, V211_SUMS, MAC_WALK_SUMS, LANDING_SUMS, TOE_SUMS), "Unknown motion release checksum")
        self.toe_v1 = digest == TOE_SUMS
        self.mac_walk = digest in (MAC_WALK_SUMS, TOE_SUMS)
        self.landing_phase = digest == LANDING_SUMS
        self.walking_policy = {TOE_SUMS: "MacMimic Xbox Toe Clearance V1",
                               MAC_WALK_SUMS: "MacMimic S49 100k",
                               LANDING_SUMS: "XSoma Landing Phase force80-100-80"}.get(digest, "XSoma")
        self.changed_walk = self.mac_walk or self.landing_phase
        self.v211 = self.changed_walk or digest == V211_SUMS
        self.v2 = self.v211 or digest == V2_SUMS
        self.rise_ticks = 600 if self.v2 else 400
        # Recorded scenario metadata only. Live transfer still depends on feedback.
        self.transfer_tick = 480 if self.v211 else (478 if self.v2 else 481)
        for line in content.decode().splitlines():
            sha, path = line.split()
            verify(self.release / path, sha)
        sys.path.insert(0, str(self.release))
        with np.load(self.bundle / "profile.npz", allow_pickle=False) as npz:
            p = self.p = dict(npz)
        require(int(p["entry"]) == (0 if self.v2 else 103368), "Unexpected rise entry")
        if self.v2:
            manifest = json.loads((self.bundle / "manifest.json").read_text())
            if self.v211:
                require(manifest["release"] == "v2.1.1" and
                        manifest["training"]["candidate"] == "opt09" and
                        manifest["actors"]["rise.onnx"] == RECOVERY09,
                        "Expected Recovery 09 from the v2.1.1 release")
                verify(self.bundle / "rise.onnx", RECOVERY09)
                source = manifest["training"]["base"]
            else:
                source = manifest["rise_source"]
            require(manifest["control_profile_sha256"] == (V211_PROFILE if self.v211 else V2_PROFILE) and
                    manifest["rise_update"] == 1000 and manifest.get("adjustment") and
                    (source["start"], source["rows"]) == (103368, 350) and
                    p["delta"].shape == (401, 31) and not np.any(p["delta"][-1]) and
                    np.array_equal(p["gains"][2:4], [1, 1]),
                    "Unexpected v2 rise profile")
        joints, motors, kin = map(load_table, ("joints", "motors", "kinematics"))
        self.joints = [r["joint_name"] for r in joints]
        self.motors = [r["motor_name"] for r in motors]
        require(self.joints == p["joints"].tolist(), "Joint order mismatch")
        # Keep the verified training profile and ONNX inputs unchanged.
        self.drive = {key: np.array(p[key], dtype=np.float64, copy=True) for key in ("kp", "kd")}
        if self.v2:
            wrists = [f"{side}_wrist_{axis}_joint" for side in ("left", "right")
                      for axis in ("yaw", "pitch", "roll")]
            ids = [self.joints.index(name) for name in wrists]
            kp, kd = (8., .35) if self.v211 else (10., .5)
            require(len(set(ids)) == 6 and np.all(self.drive["kp"][ids] == kp) and
                    np.all(self.drive["kd"][ids] == kd) and np.all(p["effort"][ids] == 3.),
                    "Unexpected V2 wrist gains or effort cap")
            if self.v211:
                require(manifest["wrist_profile"] == dict(kp=kp, kd=kd, effort_nm=3.,
                                                          joints=sorted(wrists)),
                        "Unexpected v2.1.1 wrist joint list or profile")
            else:
                # Only the previous V2 release needs the lab gain override.
                self.drive["kp"][ids] = 8.
                self.drive["kd"][ids] = .35
        for values in self.drive.values():
            values.setflags(write=False)
        require([r["name"] for r in kin] == self.motors + self.joints, "Kinematics order mismatch")
        matrix = np.array([[r[f"c{i}"] for i in range(31)] for r in kin], float)
        self.forward, self.inverse = matrix[:31], matrix[31:]
        require(np.max(abs(self.inverse @ self.forward - np.eye(31))) < 1e-10, "Bad inverse")

        def column(rows, key):
            return np.array([row[key] for row in rows], float)

        self.zero = column(kin[:31], "offset_or_effort")
        self.low = column(joints, "position_min_rad")
        self.high = column(joints, "position_max_rad")
        self.kp = column(joints, "kp_max")
        self.kd = column(joints, "kd_max")
        self.caps = column(motors, "commissioning_torque_cap_nm")
        self.rated_torque = column(motors, "rated_torque_nm")
        self.motor_low = column(motors, "soft_position_min_rad")
        self.motor_high = column(motors, "soft_position_max_rad")
        self.hard_low = column(motors, "hard_position_min_rad")
        self.hard_high = column(motors, "hard_position_max_rad")
        self.speed = column(motors, "deployment_velocity_max_rad_s")
        from ankle import Kinematics
        self.kin = Kinematics(self)
        if self.landing_phase or self.toe_v1:
            require(self.kin.geometry, "This walking package requires the FreeCAD ankle transmission")
        self.torque_axes = np.concatenate([np.arange(31)[m] for _,m in self.kin.blocks])
        require(np.all(column(motors, "poll_rate_hz")[self.torque_axes]==500),
                "Expected 500 Hz ankle torque control")
        # Verify the original affine inventory independently of the selected
        # transmission. The CAD model can violate motor bounds at combined
        # Pitch/Roll corners. Keep the per-target checks below active.
        pos, neg = self.forward.clip(min=0), self.forward.clip(max=0)
        lower = self.zero + pos @ self.low + neg @ self.high
        upper = self.zero + pos @ self.high + neg @ self.low
        require(np.all((self.low < self.high) & (self.hard_low < self.motor_low) &
                       (self.motor_high < self.hard_high)) and
                np.all((lower >= self.motor_low-1e-12) & (upper <= self.motor_high+1e-12)),
                "Joint box exceeds calibrated motor range")
        if self.kin.geometry:
            for j,m in self.kin.blocks:
                lo,hi = self.low[j],self.high[j]
                corners = [[p,r] for p in (lo[0],hi[0]) for r in (lo[1],hi[1])]
                poses = np.zeros((4,31))
                poses[:,j] = corners
                values = self.kin.motors(poses)[:,m]
                lower[m],upper[m] = values.min(axis=0),values.max(axis=0)
        self.minimum_hard_margin = float(np.minimum(lower-self.hard_low,self.hard_high-upper).min())
        self.profile = np.concatenate([np.ravel(v) for v in (
            p["q0"], p["kp"], p["kd"], p["effort"], *p["ranges"].T,
            p["gains"], p["ref"], p["delta"], self.zero, self.inverse,
            self.low, self.high, self.kp, self.kd, self.caps, float(self.v2),
        )]).astype(np.float64)
        require(np.isfinite(self.profile).all(), "Invalid profile")

    def position_fields(self, implied, measured):
        """Mirror the zero-gain ankle payload before wire quantization."""
        a = self.torque_axes
        x = np.array(implied, dtype=float, copy=True)
        actual = np.asarray(measured, dtype=float)
        require(actual.shape==x.shape and x.shape[-1:]==(31,), "Invalid motor feedback shape")
        q = actual[...,a]
        ok = (self.hard_low[a]<=q) & (q<=self.hard_high[a])
        if not ok.all():
            k = tuple(np.argwhere(~ok)[0])
            i = a[k[-1]]
            raise ValueError(f"Ankle feedback outside hard limits {self.motors[i]} q={q[k]}")
        x[...,a] = np.clip(q, self.motor_low[a], self.motor_high[a])
        return x

    def check_preview(self, bounded, measured=None):
        q = np.asarray(bounded, dtype=float)
        require(q.shape==(31,) and np.all((self.low<=q) & (q<=self.high)), "Joint preview outside limits")
        x = self.kin.motors(q)
        if measured is not None:
            # Torque mode transmits a feedback-based position with zero gains.
            # The target projection is diagnostic only and must still be finite.
            require(np.isfinite(x).all(), "Nonfinite motor projection")
            x = self.position_fields(x, measured)
        valid = ((self.motor_low-1e-12<=x) & (x<=self.motor_high+1e-12) &
                 (self.hard_low<x) & (x<self.hard_high))
        if not np.all(valid):
            errors = [f"{self.motors[i]} target={x[i]:.7f} rad "
                      f"limits=[{self.motor_low[i]:.7f}, {self.motor_high[i]:.7f}]"
                      for i in np.flatnonzero(~valid)]
            raise ValueError("Motor preview outside limits " + ", ".join(errors))
        return x


D = ct.c_double
Vector = D * 31


class Sample(ct.Structure):
    _fields_ = [("sensor", D * 69), ("waist", D * 9), ("applied", Vector)] + [
        (name, D) for name in "supine upright stationary heel elbow forward left yaw lt a connected stop sequence stamp healthy".split()
    ]


class Preview(ct.Structure):
    _fields_ = [(name, Vector) for name in "target raw inner bounded torque limited".split()] + [
        ("command", D * 3), ("mode", D), ("frame", D), ("armed", D), ("policy_ms", D),
        ("model_frame", D), ("observation", D * 1050),
    ]


def sample(sensor, waist, applied, flags, pad, seq, stamp, healthy=True):
    require(len(sensor) == 69 and len(applied) == 31 and len(flags) == 5 and len(pad.axes) == 3,
            "Wrong sample dimensions")
    data = np.concatenate((sensor, np.ravel(waist), applied, flags, pad.axes,
                           [pad.lt, pad.a, pad.connected, pad.stop, seq, stamp, healthy])).astype("d")
    require(data.nbytes == ct.sizeof(Sample), "Wrong sample size")
    return Sample.from_buffer_copy(data)


class Native:
    def __init__(self, config, *, standing=False):
        self.cfg = config
        lib = self.lib = ct.CDLL(str(HERE / "build" / "motion.so"))
        require(bool(lib.motion_geometry_enabled()) == config.kin.geometry,
                "Ankle transmission mismatch between motion and XSoma libraries")
        lib.motion_create.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.c_int]
        lib.motion_create.restype = ct.c_void_p
        lib.motion_destroy.argtypes = [ct.c_void_p]
        lib.motion_destroy.restype = None
        lib.motion_step.argtypes = [ct.c_void_p, ct.POINTER(Sample), ct.POINTER(Preview)]
        lib.motion_step.restype = ct.c_int
        lib.motion_inner.argtypes = [ct.c_void_p, ct.POINTER(D), D, ct.POINTER(Preview)]
        lib.motion_inner.restype = ct.c_int
        lib.motion_error.restype = ct.c_char_p
        self.handle = lib.motion_create(config.profile.ctypes.data, bytes(config.bundle),
                                        config.profile.nbytes, ct.sizeof(Sample), ct.sizeof(Preview), int(standing))
        if not self.handle:
            raise RuntimeError(lib.motion_error().decode())
        self.failed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.lib.motion_destroy(self.handle)
        self.handle = None

    def inner(self, sensor, stamp):
        if self.failed or not self.handle:
            raise RuntimeError("Fault latched or session closed")
        self.failed = True
        require(len(sensor) == 69, "Invalid inner feedback")
        out = Preview()
        if self.lib.motion_inner(self.handle, (D * 69)(*sensor), stamp, ct.byref(out)):
            raise RuntimeError(self.lib.motion_error().decode())
        self.cfg.check_preview(out.bounded, sensor[:31])
        self.failed = False
        return out

    def step(self, s):
        if self.failed or not self.handle:
            raise RuntimeError("Fault latched or session closed")
        out = Preview()
        self.failed = True
        require(isinstance(s, Sample) and np.isfinite(np.frombuffer(s, dtype="d")).all(), "Bad sample")
        require(all(v in (0, 1) for v in (s.supine, s.upright, s.stationary, s.lt, s.a,
                                           s.connected, s.stop, s.healthy)), "Bad flags")
        require(max(abs(s.forward), abs(s.left), abs(s.yaw)) <= 1, "Bad axis")
        rotation = np.frombuffer(s.waist, dtype="d").reshape(3, 3)
        require(np.max(abs(rotation.T @ rotation - np.eye(3))) < 1e-5 and np.linalg.det(rotation) > 0,
                "Invalid waist orientation")
        if self.lib.motion_step(self.handle, ct.byref(s), ct.byref(out)):
            raise RuntimeError(self.lib.motion_error().decode())
        if SHADOW_MODES[int(out.mode)] != "STANDING_CHECK":
            self.cfg.check_preview(out.bounded, s.sensor[:31])
        self.failed = False
        return out
