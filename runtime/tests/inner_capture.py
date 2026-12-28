"""Exercise nine 2 ms inner samples per tick against recorded CAN feedback."""
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import Config, Native, load_table, require, sample
from imu import body_rotation, waist_rotation
from sling_feedback import decode
from xsoma_check import XSomaCheck


def replay(cfg, folder):
    from motion_controller.core import Pad
    report = json.loads((folder/"report.json").read_text())
    require(report["capture_passed"] and report["observer"]["passed"] and
            report["observer"]["trial"]=="normal","Incomplete trial")
    data = np.loadtxt(folder/"state.csv",delimiter=",",skiprows=1)
    gaps = np.loadtxt(folder/"model_gaps.csv",delimiter=",")
    geo = json.loads((folder/"geometry.json").read_text())
    ticks = len(data)-1
    require(ticks in (400,cfg.rise_ticks) and geo["samples"]==geo["passed"]==ticks+1
            and data.shape==(ticks+1,75) and gaps.shape==(ticks+1,2),"Geometry or capture length")
    table = load_table("motors")
    times = [[] for _ in table]
    readings = [[] for _ in table]
    with (folder/"can.csv").open() as f:
        for r in csv.DictReader(f):
            k = int(r["motor_index"])
            times[k].append(int(r["monotonic_ns"]))
            readings[k].append(decode(r["payload_hex"],table[k])[:2])
    times = [np.asarray(t,dtype=np.int64) for t in times]
    readings = [np.asarray(x) for x in readings]
    require(all(np.all(np.diff(t)>=0) for t in times),"Unexpected receive order")
    schedule = data[:ticks,2].astype(np.int64)[:,None]+np.arange(1,10)*2_000_000
    index = [np.searchsorted(t,schedule,side="right")-1 for t in times]
    require(all(np.all(ids>=0) for ids in index),"Missing initial motor reply")
    age = max(int(np.max(schedule-t[ids])) for t,ids in zip(times,index))
    require(age<=20_000_000,"Stale recorded inner feedback")
    snapshot = np.stack([values[ids] for values,ids in zip(readings,index)],axis=-1)
    costs, margins = [], []
    with Native(cfg) as ctrl, XSomaCheck(cfg) as pd:
        for i,row in enumerate(data[:ticks]):
            sensor = row[3:72].copy()
            q = cfg.kin.joints(sensor[:31])
            state = sample(sensor,waist_rotation(body_rotation(sensor[62:]),q),q,
                           (i==0,False,False,*gaps[i]),Pad(tuple(row[-3:])),i,i/50)
            out = ctrl.step(state)
            margins.append(pd.check(sensor,out.bounded)[0].min())
            for j in range(9):
                sensor[:62] = snapshot[i,j].ravel()
                begin=time.monotonic_ns()
                inner = ctrl.inner(sensor,i/50+.002*(j+1))
                m = pd.check(sensor,inner.bounded)
                costs.append((time.monotonic_ns()-begin)/1e6)
                margins.append(m[0].min())
        require(pd.calls==ticks*10 and min(margins)>0,"Incomplete inner verification")
    return dict(scope="offline_recorded_motor_feedback",motor_io=False,outer=ticks,inner=len(costs),
                simulated_interval_ms=2,feedback_max_age_ms=age/1e6,
                compute_p99_ms=float(np.percentile(costs,99)),compute_max_ms=max(costs),
                compute_over_2ms=sum(ms>2 for ms in costs),minimum_encoded_margin_rad=min(margins))


if __name__=="__main__":
    folder=Path(sys.argv[2])
    result=replay(Config(sys.argv[1]),folder)
    print(result)
    (folder/"inner.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
