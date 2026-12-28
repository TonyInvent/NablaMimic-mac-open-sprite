"""Receive-only shadow process. The only output is a JSON diagnostic stream."""
import argparse
import base64
import json
import os
import socket
from contextlib import ExitStack
import struct
import sys
import time

import numpy as np
from bridge import Config, Native, SHADOW_MODES, require, sample
from imu import Fusion, body_rotation, waist_rotation
from motion_guard import MotionGuard

HEADER = struct.Struct("<4sHHQQQ")
STATE_BYTES = HEADER.size + 62*8
TORQUE_STATE_BYTES = STATE_BYTES + 31*8
DEADLINE_NS = 20_000_000


def receive_only(path):
    """Match the half-close handshake of XMimic ReadonlyStateServer."""
    peer = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    try:
        peer.settimeout(.1)
        peer.connect(path)
        peer.shutdown(socket.SHUT_WR)
        _, uid, _ = struct.unpack("3i", peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        require(uid == os.geteuid(), "Unexpected state server owner")
        return peer
    except BaseException:
        peer.close()
        raise


def order_hash(names):
    result = 0xcbf29ce484222325
    for name in names:
        for b in name.encode() + b"\0":
            result = ((result ^ b) * 0x100000001b3) & 0xffffffffffffffff
    return result


def fresh(stamp, now):
    require(type(stamp) is int and stamp > 0 and 0 <= now-stamp <= DEADLINE_NS,
            "Feedback outside 20 ms deadline")


class Shadow:
    def __init__(self, cfg, ctrl, xbox=None, fusion=None, motor_check=None):
        self.cfg = cfg
        self.motor_check = motor_check
        self.fusion = fusion
        require(fusion is None or fusion.pose != "sling", "Sling diagnostics cannot start a policy")
        self.motor_order = order_hash(cfg.motors)
        self.ctrl, self.xbox = ctrl, xbox
        self.report = {}
        self.guard = MotionGuard(cfg, self.report)
        self.phase = "STARTUP"
        self.seq = self.last_stamp = self.last_estimate = 0
        self.failed = False

    def update(self, record, clock=time.monotonic_ns):
        from motion_controller.core import Pad
        require(not self.failed, "Shadow fault latched")
        self.failed = True
        now = clock()
        if self.fusion:
            require("imu_p0" not in record and "waist" not in record, "Conflicting IMU sources")
            readings = record["imu_raw"]
            require(0 < len(readings) <= 64, "Missing or excessive IMU samples")
            for row in readings:
                result = self.fusion.add(row[0], row[1:])
            fresh(record["imu_rx_ns"], now)
            if "seq" not in record:
                require(self.seq == 0 and "state_b64" not in record, "Unexpected calibration record")
                self.failed = False
                return dict(calibrated=result is not None, samples=self.fusion.count, motor_io=False)
            require(result is not None, "Calibration incomplete")
        data = base64.b64decode(record["state_b64"], validate=True)
        require(len(data) in (STATE_BYTES,TORQUE_STATE_BYTES), "Bad motor record length")
        magic, version, kind, number, stamp, order = HEADER.unpack_from(data)
        expected_version = 2 if len(data)==TORQUE_STATE_BYTES else 1
        require((magic, version, kind, order) == (b"SPRT", expected_version, 1, self.motor_order),
                "State ABI or motor order")
        require(number == self.seq+1 and record["seq"] == self.seq, "Feedback sequence gap")
        estimate = record["estimate_ns"]
        fresh(stamp, now)
        fresh(estimate, now)
        require(stamp > self.last_stamp and estimate > self.last_estimate, "Timestamp regression")
        if self.seq:
            require(10_000_000 <= stamp-self.last_stamp <= 30_000_000, "Lost 50 Hz cadence")
        require(record["healthy"] is True, "Estimator unhealthy")
        flags = [record[k] for k in ("supine", "upright", "stationary")]
        require(all(type(v) is bool for v in flags), "Invalid estimator flags")
        flags.extend((record["hip_heel"], record["hip_elbow"]))
        imu = np.asarray(result["imu_p0"] if self.fusion else record["imu_p0"], float)
        require(imu.shape == (7,), "Expected P0 gyro and quaternion")
        sensor = np.concatenate((np.frombuffer(data, dtype="<f8", offset=HEADER.size, count=62), imu))
        torque = np.frombuffer(data, dtype="<f8", offset=STATE_BYTES) if version==2 else None
        if self.xbox:
            pad = self.xbox()
            require(pad.connected, "Xbox unavailable")
        else:
            keys = record["pad"]
            require(all(type(keys[k]) is bool for k in ("lt","a","connected","stop")), "Bad pad flags")
            pad = Pad(**keys)
        require(pad.connected, "Xbox disconnected")
        if pad.stop:
            self.guard.stop(number, self.phase, "operator")
            raise ValueError("Xbox operator stop")
        self.guard.observe(sensor, number, stamp, self.phase, torque=torque)
        raw_pad = pad
        pad = self.guard.requests(pad)
        if self.fusion:
            q = self.cfg.kin.joints(sensor[:31])
            waist = waist_rotation(body_rotation(imu), q)
            estimate = min(estimate, record["imu_rx_ns"])
        else:
            waist = record["waist"]
        s = sample(sensor, waist, record["applied"], flags, pad, self.seq, self.seq/50)
        out = self.ctrl.step(s)
        mode = SHADOW_MODES[int(out.mode)]
        self.phase = mode
        target = self.guard.waist_guard.apply(sensor,np.array(out.bounded),mode)
        pd = None
        if self.motor_check and mode != "STANDING_CHECK":
            metrics = self.motor_check.check(sensor,target)
            pd = dict(minimum_hard_margin_rad=float(metrics[0].min()),
                      peak_estimated_nm=float(metrics[1].max()),
                      saturation_count=int(metrics[3].sum()))
        fresh(min(stamp, estimate), clock())
        self.guard.finish_frame(number, stamp, mode,
                                flags[1] and flags[2] and not any(out.command), raw_pad)
        self.last_stamp, self.last_estimate = stamp, record["estimate_ns"]
        self.seq += 1
        self.failed = False
        return dict(seq=self.seq-1, mode=mode, frame=int(out.frame), xsoma_pd=pd,
                    guard_level=self.guard.status["level"], command=list(out.command),
                    wrist_source=self.guard.status["wrist_source"],
                    rearm_required=self.guard.status["rearm_required"],
                    preview_target=None if mode == "STANDING_CHECK" else list(target),
                    policy_ms=out.policy_ms, motor_io=False,
                    joint_clips=int(np.count_nonzero(np.asarray(out.inner) != out.bounded)),
                    torque_clips=int(np.count_nonzero(np.asarray(out.torque) != out.limited)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release")
    parser.add_argument("--state-socket", help="Read-only Sprite state server path")
    pose = parser.add_mutually_exclusive_group(required=True)
    pose.add_argument("--standing", action="store_true", help="Require 20 quiet standing samples before transfer")
    pose.add_argument("--supine", action="store_true", help="Require a validated face-up placement")
    parser.add_argument("--raw-imu", action="store_true", help="Calibrate from raw OpenIMU batches")
    parser.add_argument("--xbox", choices=["/dev/input/js0"])
    args = parser.parse_args()
    cfg = Config(args.release)
    xbox = None
    if args.xbox:
        from xbox import Xbox
        xbox = Xbox(args.xbox)
    try:
        with ExitStack() as stack:
            ctrl = stack.enter_context(Native(cfg, standing=args.standing))
            fusion = stack.enter_context(Fusion("standing" if args.standing else "supine")) if args.raw_imu else None
            from xsoma_check import XSomaCheck
            check = stack.enter_context(XSomaCheck(cfg))
            shadow = Shadow(cfg, ctrl, xbox, fusion, check)
            peer = None
            for line in sys.stdin:
                record = json.loads(line)
                if args.state_socket and "seq" in record:
                    if peer is None:
                        peer = stack.enter_context(receive_only(args.state_socket))
                    require("state_b64" not in record, "Two motor state sources")
                    record["state_b64"] = base64.b64encode(peer.recv(TORQUE_STATE_BYTES+1))
                print(json.dumps(shadow.update(record), allow_nan=False), flush=True)
    finally:
        if xbox:
            xbox.close()


if __name__ == "__main__":
    main()
