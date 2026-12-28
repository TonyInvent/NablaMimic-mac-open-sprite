"""Static OpenIMU calibration and pose diagnostics without a motor connection."""
import argparse
import csv
import ctypes as ct
import json
from pathlib import Path

import numpy as np

from bridge import HERE, require


class Fusion:
    # One 50 Hz supervisor period, measured on the sensor clock.
    MAX_ACCEL_CLIP_NS = 20_000_000

    def __init__(self, pose):
        require(pose in ("sling", "supine", "standing"), "Select an explicit startup pose")
        self.pose = pose
        lib = self.lib = ct.CDLL(str(HERE / "build" / "motion.so"))
        lib.fusion_new.argtypes = [ct.c_int]
        lib.fusion_new.restype = ct.c_void_p
        lib.fusion_free.argtypes = [ct.c_void_p]
        lib.fusion_free.restype = None
        lib.fusion_update.argtypes = [ct.c_void_p, ct.c_uint64, ct.POINTER(ct.c_int16), ct.POINTER(ct.c_double)]
        lib.fusion_update.restype = ct.c_int
        lib.fusion_error.restype = ct.c_char_p
        self.handle = lib.fusion_new(int(pose == "supine"))
        self.failed = False
        self.count = 0
        self.last_unclipped_ns = None
        self.accel_clip_ns = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.lib.fusion_free(self.handle)
        self.handle = None

    def add(self, ns, counts):
        require(self.handle and not self.failed, "IMU session closed or fault latched")
        self.failed = True
        require(type(ns) is int and 0 < ns < 2**64, "Invalid sensor timestamp")
        require(len(counts) == 6 and all(type(v) is int and -32768 < v <= 32767 for v in counts)
                and 32767 not in counts[3:],
                "Invalid or saturated OpenIMU reading")
        clipped = 32767 in counts[:3]
        if clipped:
            require(self.last_unclipped_ns is not None, "Invalid or saturated OpenIMU reading")
            require(ns-self.last_unclipped_ns <= self.MAX_ACCEL_CLIP_NS,
                    "Persistent OpenIMU accelerometer clipping")
        # The native filter gives a 4 g vector zero correction weight. Preserve
        # each raw frame and its gyro integration interval, including clipped frames.
        data = (ct.c_double*13)()
        status = self.lib.fusion_update(self.handle, ns, (ct.c_int16*6)(*counts), data)
        if status < 0:
            raise ValueError(self.lib.fusion_error().decode())
        self.failed = False
        self.count += 1
        if not status:
            return None
        if not clipped:
            self.last_unclipped_ns = ns
        self.accel_clip_ns = ns-self.last_unclipped_ns
        return dict(imu_p0=data[:7], up_body=data[7:10], gyro_bias_body_rad_s=data[10:13])


def body_rotation(p0):
    # Undo the fixed P0 mount. Absolute world heading remains unobservable.
    w, x, y, z = p0[3:]
    return np.array([[-2*(x*z+w*y), -2*(x*y-w*z), 2*(y*y+z*z)-1],
                     [-2*(y*z-w*x), 2*(x*x+z*z)-1, -2*(x*y+w*z)],
                     [2*(x*x+y*y)-1, -2*(y*z+w*x), -2*(x*z-w*y)]])


def waist_rotation(root, q):
    # Release joint indices 12 and 13 rotate around +X and -Z respectively.
    c, s = np.cos(q[12]), np.sin(q[12])
    u, v = np.cos(q[13]), -np.sin(q[13])
    return root @ np.array([[u,-v,0], [c*v,c*u,-s], [s*v,s*u,c]])


def check_capture(path, pose):
    fields = ("raw_ax", "raw_ay", "raw_az", "raw_gx", "raw_gy", "raw_gz")
    previous = None
    with path.open() as f, Fusion(pose) as fusion:
        for row in csv.DictReader(f):
            tick = int(row["sensor_tick_us"])
            require(0 <= tick < 65536, "Bad sensor tick")
            rx = int(row["kernel_rx_ns"])
            if previous is None:
                start = ns = rx
            else:
                require(0 <= rx-last_rx < 30_000_000, "Capture gap")
                ns += ((tick-previous) % 65536)*1000
            previous, last_rx = tick, rx
            result = fusion.add(ns, [int(row[k]) for k in fields])
            if result:
                return dict(source=path.name, pose=pose, samples=fusion.count,
                            sensor_seconds=(ns-start)/1e9, motor_io=False,
                            policy_started=False, **result)
    raise ValueError("Incomplete stationary window")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose", required=True, choices=("sling", "supine"))
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check_capture(args.csv, args.pose), indent=2))
