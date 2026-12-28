"""Replay measured zero-gain group timing in the device-free contact model."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from wrist_contact import Config, body_rotation, reconstruct, require, rollout


def schedules(path):
    frames = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            require(row["powered"] == "0", "Expected a disabled trace")
            if row["group"] != "1":
                continue
            seq = int(row["sequence"])
            feedback = int(row["feedback_ns"])
            begin = int(row["call_begin_ns"]) - feedback
            end = int(row["hardware_received_ns"]) - feedback
            require(0 < begin <= end < 20_000_000, "Invalid TX timestamps")
            group = frames.setdefault(seq, {})
            key = row["interface"], row["motor_id"]
            require(key not in group, "Repeated motor in a group")
            group[key] = feedback, begin, end
    require(set(frames) == set(range(2,402)), "Missing group")
    early, late = [], []
    for seq in range(2,402):
        group = frames[seq]
        stamps, begin, end = zip(*group.values())
        require(len(group)==31 and group.keys()==frames[2].keys() and len(set(stamps))==1,
                "Incoherent action group")
        early.append(min(begin)//2_000_000)
        late.append((max(end)+1_999_999)//2_000_000)
    return {"early": early, "late": late}


if __name__ == "__main__":
    release, capture, trace, destination = sys.argv[1:]
    cfg = Config(release)
    from motion_controller.simulation import Scene
    x = np.loadtxt(Path(capture)/"state.csv",delimiter=",",skiprows=1)[-1,3:72]
    start = reconstruct(Scene(cfg.bundle), cfg.kin.joints(x[:31]), body_rotation(x[62:])).qpos.copy()
    with Path(destination).open("x") as f:
        for name, ticks in schedules(Path(trace)).items():
            for cap in (.03, 2.7, 3.):
                row = rollout(cfg,start,0,"support",cap,schedule=ticks)
                row.update(timing=name, delays_ms=[2*t for t in ticks])
                print(json.dumps(row,allow_nan=False),file=f,flush=True)
                print(name, cap, row["reason"], row["time_s"], row["peak_waist_rad_s"],flush=True)
