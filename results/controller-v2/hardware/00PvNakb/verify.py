"""Validate 00PvNakb and summarize the measured trajectory on macOS with NumPy."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

root = Path(__file__).resolve().parent
for line in (root / "SHA256SUMS").read_text().splitlines():
    digest, rel = line.split("  ", 1)
    if hashlib.sha256((root / rel).read_bytes()).hexdigest() != digest:
        raise ValueError(rel)

def records(name):
    with (root / name).open(newline="") as f:
        return list(csv.DictReader(f))

def array(rows, key, dtype=float):
    return np.array([row[key] for row in rows], dtype=dtype)

robot = records("replays/robot.csv")
frames = records("active/supervisor.csv")
assert len(robot) == 401 and len(frames) == 402
ticks = array(robot,"tick",int)
assert np.array_equal(ticks, np.arange(401))
assert np.array_equal(array(frames[1:],"sample",int),ticks+2)
good = array(robot,"upright",int)
intervals = np.flatnonzero(np.diff(np.r_[0,good,0])).reshape(-1,2)
assert intervals.tolist() == [[363,396]]
print("Upright intervals in ticks [start, stop)", intervals.tolist())
print("Longest streak", max(b-a for a,b in intervals), "required", 50)
playback = json.loads((root/"replays/playback.json").read_text())
assert playback["max_error_rad"] == 0 and playback["matched"] == 400
assert playback["fault"]["tick"] == 400 and playback["fault"]["reason"] == "Rise timeout"
print("Jetson replay result", playback)

with np.load(root/"replays/timing.npz",allow_pickle=False) as data:
    assert np.array_equal(data["tick"], np.arange(400))
    assert np.array_equal(data["feedback_ns"], array(frames[1:401],"feedback_ns",np.int64))
    assert len(set(data["motor_names"])) == 31
    for field in ("first_call_ns","driver_upper_ns","tx_receipt_ns"):
        offsets = data[field]
        assert offsets.shape == (400,31) and np.all(offsets>0)
        group = offsets.min(1) if field == "first_call_ns" else offsets.max(1)
        print(field, "P50/P99/max ms", np.round(np.percentile(group,[50,99,100])/1e6,4))

cases = json.loads((root/"replays/models.json").read_text())
assert len(cases)==6 and all(v["passed"] for v in cases.values())
ref = [records("replays/"+key+".csv") for key in cases]
for i in [250,260,270,280,363,396,400]:
    print("Tick", i)
    for key in ("inferred_root_height_m","root_Rzz","left_knee_joint"):
        sims = [float(case[i][key]) for case in ref]
        print(" ",key, "robot %.4f   simulation %.4f to %.4f" %
              (float(robot[i][key]),min(sims),max(sims)))
