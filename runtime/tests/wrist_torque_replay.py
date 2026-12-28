"""Resample a saved disabled CAN trace into torque-aware supervisor frames."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bridge import Config, load_table, require
from motion_guard import MotionGuard
from sling_feedback import decode


def replay(cfg, folder):
    meta = json.loads((folder/"can.json").read_text())
    ref = json.loads((folder/"motors.json").read_text())
    require(meta["passed"] and ref["passed"] and meta["enable_attempts"] == 0
            and meta["nonzero_gain_or_feedforward_tx"] == 0 and ref["disabled_observed"] == 31,
            "Expected a complete zero-gain capture")
    table = load_table("motors")
    streams = [[] for _ in table]
    wrist_replies = 0
    with (folder/"can.csv").open() as f:
        for row in csv.DictReader(f):
            j = int(row["motor_index"])
            require(0 <= j < 31,"Invalid CAN motor index")
            streams[j].append((int(row["monotonic_ns"]), *decode(row["payload_hex"],table[j])[:3]))
            if "_wrist_" in cfg.motors[j]:
                wrist_replies += 1
    times = np.arange(max(s[0][0] for s in streams),min(s[-1][0] for s in streams)+1,
                      20_000_000,dtype=np.int64)
    require(len(times)>=400,"Short disabled capture")
    samples = np.empty((len(times),3,31))
    max_age = 0
    for j, stream in enumerate(streams):
        motor = ref["motors"][j]
        require(motor["name"]==cfg.motors[j] and motor["rx"]==len(stream),"Inventory mismatch")
        stamps = np.array([v[0] for v in stream],dtype=np.int64)
        require(np.all(np.diff(stamps)>=0),"Unordered feedback")
        indices = np.searchsorted(stamps,times,side="right")-1
        max_age = max(max_age,int(max(times-stamps[indices])))
        raw = np.array([v[1:] for v in stream])
        require(abs(abs(raw[:,2]).max()-motor["peak_torque_nm"])<1e-9,"Decoded torque mismatch")
        samples[:,:,j] = raw[indices]
    require(max_age < 20_000_000,"Stale feedback")
    report = dict(device_access=False,raw_replies=sum(map(len,streams)),frames=len(times),
                  max_age_ms=max_age/1e6,verified_disabled_frames=sum(map(len,streams)),
                  wrist_disabled_frames=wrist_replies)
    guard = MotionGuard(cfg,report,require_torque=True)
    for i,(t,row) in enumerate(zip(times,samples),1):
        guard.observe(row[:2].ravel(),i,int(t),"RISE",torque=row[2])
    return report


if __name__=="__main__":
    cfg=Config(sys.argv[1])
    print(json.dumps(replay(cfg,Path(sys.argv[2])),indent=2,allow_nan=False))
