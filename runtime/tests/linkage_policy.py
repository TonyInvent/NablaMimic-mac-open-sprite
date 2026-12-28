"""Numerical policy comparison only. Audit torque-mode position fields without a CAN process."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bridge import Config, Native, MODES, require
from xsoma_check import XSomaCheck
from replay import recordings, packet, check_reference, limits


def compare(cfg):
    require(cfg.kin.geometry, "Expected geometry build")
    z=recordings(cfg)
    outputs=[]
    violations=[]
    with Native(cfg) as ctrl, XSomaCheck(cfg) as pd:
        for i in range(len(z["sensor"])):
            s=packet(z,i)
            out=ctrl.step(s)
            require(MODES[int(out.mode)]==z["mode"][i] and out.frame==z["frame"][i],
                    f"Mode or frame mismatch at tick {i}")
            outputs.append(out)
            try:
                cfg.check_preview(out.bounded)
            except ValueError as exc:
                require("Motor preview" in str(exc),str(exc))
                q=np.array(out.bounded)
                sensor=z["sensor"][i]
                fields=cfg.check_preview(q,sensor[:31])
                a=cfg.torque_axes
                require(np.array_equal(fields[a],np.clip(sensor[a],cfg.motor_low[a],cfg.motor_high[a])),
                        "Torque-mode position mismatch")
                encoded=pd.check(sensor,q)
                require(not encoded[4:6,a].any() and np.array_equal(q,out.bounded),
                        "Unexpected ankle gains or target change")
                x=cfg.kin.motors(q)
                excess=np.maximum(cfg.motor_low-x,x-cfg.motor_high)
                for k in np.flatnonzero(excess>1e-12):
                    require(k in a, "Non-ankle preview violation")
                    name=cfg.motors[k]
                    j=cfg.joints.index(name.split("_")[0]+"_ankle_pitch_joint")
                    violations.append(dict(tick=i,phase=MODES[int(out.mode)],motor=name,
                        pitch_roll_deg=np.degrees(q[j:j+2]).tolist(),motor_rad=float(x[k]),
                        measured_rad=float(sensor[k]),field_rad=float(fields[k]),
                        soft_excess_deg=float(np.degrees(excess[k])),
                        hard_excess_deg=float(np.degrees(max(cfg.hard_low[k]-x[k],x[k]-cfg.hard_high[k],0)))))
    audit=limits(cfg,z,outputs)
    require(len(violations)==audit["projected_motor_rad"]["samples"] and
            not audit["bounded_motor_rad"]["samples"] and not audit["projected_motor_hard_rad"]["samples"],"Motor violation count mismatch")
    return dict(scope="device_free_reference_comparison",motor_io=False,frames=len(outputs),
                errors=check_reference(cfg,z,outputs),limits=audit,projected_soft=violations,verified_pd_ticks=pd.calls)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("release")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    result=compare(Config(args.release))
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["frames"],result["errors"])
    print(result["limits"]["bounded_motor_rad"],result["verified_pd_ticks"])
