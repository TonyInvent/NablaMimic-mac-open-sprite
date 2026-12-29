"""Replay the final OWWsb4dm Xbox and sensor trace through both native controllers."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bridge import Config, Native, require, sample
from imu import body_rotation, waist_rotation
from replay import recordings, packet


def compare(cfg, trace, out):
    from motion_controller.core import Pad
    import onnxruntime as ort
    with trace.open() as stream:
        rows=list(csv.DictReader(stream))
    require([int(r["sample"]) for r in rows]==list(range(9134,10134)), "Wrong trace")
    require(all(r["connected"]=="True" and r["lt"]=="True" and r["armed"]=="1"
                and r["a"]=="False" and r["guard"]=="normal" for r in rows[:-1]),"Unexpected inputs")
    def cols(names):
        return np.array([[float(row[n]) for n in names] for row in rows])
    sensor=cols([m+unit for unit in ("_rad","_rad_s") for m in cfg.motors]+
                "gyro_x gyro_y gyro_z qw qx qy qz".split())
    angles=cfg.kin.joints(sensor[:,:31])
    axes=cols(["stick_forward","stick_left","stick_yaw"])
    original=cols(["vx","vy","yaw_rate"])
    time_ns=cols(["feedback_ns"])[:,0]
    applied=np.array([[float(row[j+"_requested_rad"]) for j in cfg.joints] for row in rows[:-1]])
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    policy=ort.InferenceSession(str(cfg.bundle/"velocity.onnx"),opts,providers=["CPUExecutionProvider"])
    z=recordings(cfg)
    commands=[]
    raw=[]
    targets=[]
    worst=0.
    with Native(cfg) as ctrl:
        # The trace begins mid-stride. Reach velocity mode using the release replay.
        for i in range(700):
            ctrl.step(packet(z,i))
        # Recover the pre-trace command state. The initial policy history is unknown.
        for j in range(218):
            pad=Pad((1.,0.,-1. if j>=78 else 0.),lt=True)
            step=700+j
            if not j:
                ctrl.step(packet(z,699,Pad(lt=True),seq=step))
            ctrl.step(packet(z,699,pad,seq=step+1))
        for i,(x,stick) in enumerate(zip(sensor,axes)):
            step=919+i
            waist=waist_rotation(body_rotation(x[62:]),angles[i])
            flags=(False,True,False,.1,.022)
            state=sample(x,waist,angles[0] if not i else applied[i-1],flags,
                         Pad(tuple(stick),True),step,step/50)
            y=ctrl.step(state)
            require(y.mode==2 and y.armed,"Unexpected mode")
            obs=np.asarray(y.observation[:993],dtype=np.float32).reshape(1,993)
            expected=policy.run(None,{"obs":obs})[0].reshape(-1)
            worst=max(worst,float(np.max(abs(expected-y.raw[:]))))
            commands.append(list(y.command))
            raw.append(list(y.raw))
            targets.append(list(y.bounded))
        # Repeated sign changes on each translation axis and independent yaw.
        prev=np.array(commands[-1])
        for j in range(850):
            u=[(1.,1.,1.),(-1.,-1.,-1.),(1.,1.,1.),(0.,0.,0.)][min(j//210,3)]
            step=1919+j
            y=ctrl.step(packet(z,699,Pad(u,lt=True),seq=step))
            cmd=np.array(y.command)
            goal=np.array(u)*[.70 if u[0]>=0 else .50,.50,.70]
            if out.name!="baseline":
                for k in (0,1):
                    if prev[k]*goal[k]<0:
                        require(abs(cmd[k]-np.sign(prev[k])*max(abs(prev[k])-.0035,0))<1e-10,
                                "Reversal did not brake to zero")
            require(abs(cmd[2]-prev[2])<=.004000001,"Yaw rate changed")
            prev=cmd
    commands=np.asarray(commands)
    require(worst<=1e-5,"Raw policy mismatch")
    require(np.max(abs(commands[:,1:]-original[:,1:]))<1e-9,"Unexpected lateral or turn change")
    require(np.max(abs(commands[:889]-original[:889]))<1e-9,"Pre-reversal commands changed")
    def crossing(v):
        return int(np.flatnonzero((np.arange(len(v))>=888)&(v>=-1e-9))[0])
    old,new=map(crossing,(original[:,0],commands[:,0]))
    if out.name=="baseline":
        require(np.max(abs(commands-original))<1e-9,"Baseline mismatch")
    else:
        require(new<old and abs(commands[new,0])<1e-10,"Reversal unchanged")
    out.mkdir(exist_ok=True)
    np.savez(out/"replay.npz",commands=commands,raw=raw,targets=targets)
    summary=dict(frames=len(rows),scope="fixed recorded feedback, no plant response",history_seed="synthetic",
                 first_forward_sample=10022,old_zero=old+9134,new_zero=new+9134,
                 original_s=(time_ns[old]-time_ns[888])/1e9,replay_s=(time_ns[new]-time_ns[888])/1e9,
                 max_policy_error=worst,peak_lean_command=float(commands[882,0]),
                 final_accepted_row_command=float(commands[-2,0]),final_computed_command=float(commands[-1,0]))
    if out.name!="baseline":
        with np.load(out.parent/"baseline/replay.npz") as base:
            summary["pre_change_raw_error"]=float(abs(base["raw"][:889]-raw[:889]).max())
            require(summary["pre_change_raw_error"]==0,"Policy changed before reversal")
        with (out/"commands.csv").open("w",newline="") as f:
            w=csv.writer(f)
            w.writerow(["sample","relative_s","forward_stick","old_vx","replayed_vx","original_request_sent"])
            for i,row in enumerate(rows):
                w.writerow([row["sample"],(time_ns[i]-time_ns[-1])/1e9,axes[i,0],original[i,0],commands[i,0],bool(row["request_ns"])])
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("release")
    ap.add_argument("trace",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    compare(Config(args.release),args.trace,args.out)
