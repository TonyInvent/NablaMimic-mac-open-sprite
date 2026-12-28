"""Device-free full-body PD validation using a recorded disabled supine capture."""
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bridge import Config, Native, require, sample
from imu import body_rotation, waist_rotation
from replay import stats
from xsoma_check import XSomaCheck


def verify(cfg, rows, geometry):
    from motion_controller.core import Pad
    clock = time.monotonic_ns
    elapsed, policy, encoded, targets = [], [], [], []
    # The input is a static capture. The floor plane and hip clearances are modeled.
    with Native(cfg) as ctrl, XSomaCheck(cfg) as pd:
        start = clock()
        for i in range(cfg.rise_ticks+1):
            index=min(i,len(rows)-1)
            row=rows[index]
            due = start + 20000000*i
            time.sleep(max(0,due-clock())/1e9)
            sensor = row[3:72]
            q = cfg.kin.joints(sensor[:31])
            waist = waist_rotation(body_rotation(sensor[62:]),q)
            state = sample(sensor,waist,q,(i==0,False,False,*geometry[index]),
                           Pad(tuple(row[-3:])),i,i/50)
            if i==cfg.rise_ticks:
                for expected in ("Rise timeout","latched"):
                    try:
                        ctrl.step(state)
                    except RuntimeError as exc:
                        require(expected in str(exc),str(exc))
                    else:
                        raise AssertionError("Expected rise timeout and latch")
                break
            out = ctrl.step(state)
            require(out.mode==0,"Unexpected mode on static feedback")
            encoded.append(pd.check(sensor,out.bounded))
            targets.append(list(out.bounded))
            elapsed.append((clock()-due)/1e6)
            policy.append(out.policy_ms)
        require(pd.calls==cfg.rise_ticks,"Unexpected PD count")
    a = np.array(encoded)
    axes = cfg.torque_axes
    projected = cfg.kin.motors(np.array(targets))[:,axes]
    excess = np.maximum(projected-cfg.hard_high[axes],cfg.hard_low[axes]-projected)
    require(not a[:,4:6,axes].any(),"Embedded ankle gains")
    diagnostics = {cfg.motors[j]:dict(ticks=int((v>0).sum()),worst_tick=int(v.argmax()),
                   max_excess_deg=float(np.degrees(v.max()))) for j,v in zip(axes,excess.T) if v.max()>0}
    return dict(scope="offline_static_supine_xsoma_pd",motor_io=False,drive_authorization=False,
                contact_source="model only",frames=len(a),policy_ms=stats(policy),
                scheduled_ms=stats(elapsed),rise_timeout_latched_tick=cfg.rise_ticks,
                virtual_ankle_hard_excursions=diagnostics,
                minimum_encoded_hard_margin_rad=float(a[:,0].min()),
                saturation_count=int(a[-1,3].sum()), control_period_ms=20,
                motors=[dict(name=name,margin_rad=a[:,0,j].min(),peak_estimate_nm=a[:,1,j].max(),
                             xsoma_calculation_cap_nm=a[0,2,j],saturations=int(a[-1,3,j]),
                             max_encoded_kp=a[:,4,j].max(),max_encoded_kd=a[:,5,j].max())
                        for j,name in enumerate(cfg.motors)])


def inject(cfg):
    sensor = np.r_[cfg.kin.motors(np.zeros(31)),np.zeros(38)]
    joint = np.zeros(31)
    with XSomaCheck(cfg) as pd:
        nominal = pd.check(sensor,joint)
        for k,gain in enumerate(("kp","kd")):
            value = cfg.drive[gain] @ (cfg.inverse**2)
            value[[i for i,n in enumerate(cfg.motors) if "ankle_" in n]] = 0.
            step = [500.,5.][k]/4095
            require(np.max(abs(nominal[4+k]-value))<=step+1e-9,"Encoded gain mismatch")
        for row in cfg.forward:
            for target in (np.where(row>=0,cfg.high,cfg.low),np.where(row>=0,cfg.low,cfg.high)):
                pd.check(sensor,target)
    faults = []
    for case in ("joint_limit","motor_limit","nan","velocity"):
        with XSomaCheck(cfg) as pd:
            x,y = sensor.copy(),joint.copy()
            if case=="joint_limit":
                y[17] = cfg.high[17]+.01
            elif case=="motor_limit":
                x[1] = cfg.hard_high[1]+.01
            elif case=="nan":
                x[5] = np.nan
            else:
                x[33] = cfg.speed[2]+1
            try:
                pd.check(x,y)
            except (ValueError, RuntimeError):
                try:
                    pd.check(sensor,joint)
                except ValueError as exc:
                    require("latched" in str(exc),str(exc))
                    faults.append(case)
    require(len(faults)==4,"PD rejection or latch failed")
    return faults


if __name__=="__main__":
    cfg = Config(sys.argv[1])
    folder = Path(sys.argv[2])
    info = json.loads((folder/"report.json").read_text())
    geo = json.loads(Path(sys.argv[3]).read_text())
    require(info["capture_passed"] and info["disabled_observed"]==31 and
            geo["source"]=="captured_pose_model_estimate" and geo["passed"]==geo["samples"]==401,
            "Missing disabled or geometric evidence")
    rows = np.loadtxt(folder/"state.csv",delimiter=",",skiprows=1)
    gaps = np.loadtxt(sys.argv[4],delimiter=",")
    require(rows.shape==(401,75) and gaps.shape==(401,2) and np.isfinite(gaps).all(),
            "Input length or geometry")
    faults = inject(cfg)
    result = verify(cfg,rows,gaps)
    result.update(injected_faults_latched=faults,extreme_targets=62)
    Path(sys.argv[5]).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print({k:v for k,v in result.items() if k!="motors"})
    require(result["scheduled_ms"]["over_20ms"]==0,"Missed replay deadline")
