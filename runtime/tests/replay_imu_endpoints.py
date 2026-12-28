"""Compare archived OpenIMU values with the Python reader and native filter offline."""
from collections import Counter
import csv
import json
from pathlib import Path
import socket
import struct
import sys
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import require
from imu import Fusion
import qualify_sling as sling


AXES = ("raw_ax", "raw_ay", "raw_az", "raw_gx", "raw_gy", "raw_gz")


def check_calibration_rejection(row):
    """A clipped sample must still fail during startup calibration."""
    payload = struct.pack(">H7h", *row)
    packet = struct.pack("=IBBxx", 1, 16, 1) + payload + bytes(48)
    sock = Mock()
    sock.recvmsg.side_effect = [(packet, [(socket.SOL_SOCKET, 35, struct.pack("=qq",1,0))],0,None)]
    with Fusion("sling") as fusion, patch.object(sling.time, "time_ns", return_value=1_000_000_000):
        try:
            next(sling.imu_stream(sock, fusion, {}))
        except ValueError as exc:
            require(str(exc) == "Invalid or saturated OpenIMU reading", str(exc))
            return
    raise AssertionError("Calibration accepted an endpoint")


def audit(path):
    with path.open() as stream:
        header = next(csv.reader(stream))
        indices = [header.index(k) for k in ("sensor_tick_us", *AXES, "raw_temp")]
        rows = np.loadtxt(stream, delimiter=",", usecols=indices, dtype=np.int64, ndmin=2)
    require(len(rows)>0 and np.all((rows[:,0]>=0) & (rows[:,0]<65536)), "Invalid ticks")
    require(np.all((rows[:,1:]>=-32768) & (rows[:,1:]<=32767)), "Invalid signed word")
    counts = rows[:,1:7]
    mask = (counts==-32768) | (counts==32767)
    hits = np.flatnonzero(mask.any(axis=1))
    by_axis = Counter(f"{AXES[j]}={counts[i,j]}" for i,j in zip(*np.where(mask)))
    for i in hits:
        check_calibration_rejection(rows[i].tolist())
    report = dict(file=str(path), frames=len(rows), clipped_frames=len(hits), endpoints=by_axis,
                  longest_run=max((len(g) for g in np.split(hits, np.flatnonzero(np.diff(hits)>1)+1)),default=0))
    require(not mask[:,3:].any() and not (counts==-32768).any(), "Unexpected endpoint class")
    # Compare the native estimator to a zero-accelerometer-trust control on identical sensor ticks.
    ticks = np.r_[0, np.diff(rows[:,0]) % 65536].cumsum()*1000 + 1
    with Fusion("sling") as a, Fusion("sling") as b:
        ready = clips = max_clip_ns = 0
        for i,stamp in enumerate(ticks.tolist()):
            raw = counts[i].tolist()
            actual = a.add(stamp,raw)
            if 32767 in raw[:3]:
                raw[:3] = [0,0,0]
            reference = b.add(stamp,raw)
            require(actual==reference, f"Estimator difference at {path} row {i+1}")
            ready += int(actual is not None)
            clips += int(a.accel_clip_ns>0)
            max_clip_ns = max(max_clip_ns,a.accel_clip_ns)
    require(clips==len(hits), "Incorrect clip accounting")
    report.update(native_outputs=ready, accepted_clips=clips, max_clip_ns=max_clip_ns,
                  identical_to_gyro_only_at_endpoints=True)
    return report


if __name__ == "__main__":
    require(len(sys.argv)>1, "Provide one or more OpenIMU CSV recordings")
    for filename in sys.argv[1:]:
        print(json.dumps(audit(Path(filename))),flush=True)
