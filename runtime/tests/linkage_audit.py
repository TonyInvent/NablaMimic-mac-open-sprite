"""Validate the FreeCAD ankle solution on recorded data and simulated coordinates only."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from bridge import Config, require
from calibration.fit import fit


def stats(e):
    return dict(rms_deg=float(np.degrees(np.sqrt(np.mean(e*e)))),
                axis_rms_deg=np.degrees(np.sqrt(np.mean(e*e,axis=0))).tolist(),
                peak_deg=float(np.degrees(abs(e).max())))


def residual(links, q, u):
    """Independent 3D distance check from the JSON, in millimeters."""
    p,r=q.T
    c,s=np.cos(p),np.sin(p)
    cr,sr=np.cos(r),np.sin(r)
    residuals=[]
    for rod,v in zip(links,u.T):
        x,y,z=rod["foot_anchor"]
        T=z*cr+y*sr
        anchor=np.stack((x*c+T*s,y*cr-z*sr,-x*s+T*c),1)
        x,y,z=rod["neutral_arm"]
        tip=rod["center"]+np.stack((x+0*v,y*np.cos(v)+z*np.sin(v),z*np.cos(v)-y*np.sin(v)),1)
        residuals.append(np.linalg.norm(tip-anchor,axis=1)-rod["rod_length"])
    return np.stack(residuals,1)


def audit(cfg,dest):
    require(cfg.kin.geometry,"Expected the CAD transmission")
    specs=json.loads((ROOT/"calibration/geometry.json").read_text())["documents"]
    kin=cfg.kin
    report=dict(motor_io=False,minimum_box_hard_margin_rad=cfg.minimum_hard_margin)
    rows=[]
    for side,(j,m) in enumerate(kin.blocks):
        name=("left","right")[side]
        fit(name)  # Verify the original hashes, grid and affine conventions.
        samples=np.loadtxt(ROOT/"calibration"/f"{name}_ankle.csv",delimiter=",",skiprows=1)
        links=specs[side]["links"]
        q=np.zeros((25,31))
        q[:,j]=samples[:,:2]
        pred=kin.motors(q)[:,m]
        meas=np.zeros_like(q)
        meas[:,m]=samples[:,2:]
        inv=kin.joints(meas)[:,j]
        fwd_error=pred-meas[:,m]
        inv_error=inv-q[:,j]
        closure=residual(links,q[:,j],pred)
        require(abs(closure).max()<1e-8,"CAD assembly mismatch")
        for i in range(25):
            rows.append([name,i,*samples[i],*pred[i],*fwd_error[i],*inv[i],*inv_error[i]])
        report[name]=dict(samples=len(samples),motor_error=stats(fwd_error),
            joint_error=stats(inv_error),peak_closure_mm=float(abs(closure).max()),
            measured_max_rod_residual_mm=float(abs(residual(links,q[:,j],meas[:,m])).max()),
            old_affine_motor_error=stats((q@cfg.forward.T+cfg.zero-meas)[:,m]),
            corners=[],outside_soft=0,outside_hard=0)
        require(abs(fwd_error).max()<.003 and abs(inv_error).max()<.003,"Check signs or dimensions")
        lo,hi=cfg.low[j],cfg.high[j]
        for p in (lo[0],hi[0]):
            for r in (lo[1],hi[1]):
                pose=np.zeros(31)
                pose[j]=p,r
                pos=kin.motors(pose)[m]
                soft=np.maximum(pos-cfg.motor_high[m],cfg.motor_low[m]-pos)
                hard=np.maximum(pos-cfg.hard_high[m],cfg.hard_low[m]-pos)
                rejected=False
                try:
                    cfg.check_preview(pose)
                except ValueError as e:
                    require("Motor preview" in str(e),str(e))
                    rejected=True
                require(rejected==bool(np.any(soft>1.e-12)),"Preview guard mismatch")
                fields=cfg.check_preview(pose,np.zeros(31))
                require(not fields[m].any(),"Torque preview field mismatch")
                report[name]["corners"].append(dict(q=[p,r],motor=pos.tolist(),
                    strict_rejected=rejected,torque_fields=fields[m].tolist(),
                    soft_excess_deg=np.degrees(soft.clip(min=0)).tolist(),
                    hard_excess_deg=np.degrees(hard.clip(min=0)).tolist()))
    with (dest/"measurements.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow("side index pitch roll A B predicted_A predicted_B error_A error_B recovered_pitch recovered_roll error_pitch error_roll".split())
        writer.writerows(rows)
    p=np.unique(np.r_[np.linspace(-.386,.425,201),-.262,.262,-.087,.087,0,.386])
    r=np.unique(np.r_[np.linspace(-.386,.386,201),-.262,.262,-.087,.087,0])
    pairs=np.stack(np.meshgrid(p,r),axis=-1).reshape(-1,2)
    rng=np.random.default_rng(211)
    worst={}
    def bound(key,x,limit):
        v=float(np.max(np.abs(x)))
        worst[key]=max(worst.get(key,0.),v)
        require(v<limit,f"{key} check failed at {v}")
    for batch in np.array_split(pairs,45):
        q=rng.uniform(cfg.low,cfg.high,(len(batch),31))
        for j,m in kin.blocks:
            q[:,j]=batch
        dq=rng.uniform(-8,8,q.shape)
        u,du=kin.motors(q,dq)
        back,dback=kin.joints(u,du)
        bound("roundtrip_rad",back-q,2e-11)
        bound("velocity_rad_s",dback-dq,1e-8)
        G=kin.jacobian(q)
        B=kin.jacobian(u,inverse=True)
        for side,(j,m) in enumerate(kin.blocks):
            info=report[("left","right")[side]]
            for mode in ("soft","hard"):
                lo,hi=(cfg.motor_low,cfg.motor_high) if mode=="soft" else (cfg.hard_low,cfg.hard_high)
                info["outside_"+mode]+=int(((u[:,m]<lo[m])|(u[:,m]>hi[m])).any(1).sum())
            bound("closure_mm",residual(specs[side]["links"],q[:,j],u[:,m]),1e-8)
            J=G[:,m,j]
            bound("condition",np.linalg.cond(J),1e4)
            bound("inverse",B[:,j,m]@J-np.eye(2),1e-9)
            torque=rng.uniform(-10,10,batch.shape)
            tau_m=np.einsum("nji,nj->ni",B[:,j,m],torque)
            bound("power_w",(tau_m*du[:,m]-torque*dq[:,j]).sum(1),1e-7)
            for axis in range(j.start,j.stop):
                h=1.e-6*np.eye(31)[axis]
                fd=(kin.motors(q+h)-kin.motors(q-h))/(2e-6)
                bound("derivative",fd[:,m]-G[:,m,axis],1e-6)
    u=rng.uniform(cfg.hard_low,cfg.hard_high,(20000,31))
    bound("encoder_roundtrip_rad",kin.motors(kin.joints(u))-u,2e-11)
    for fn,value in [(kin.motors,np.nan),(kin.joints,np.inf),(kin.joints,2*np.pi)]:
        x=np.zeros(31)
        x[4]=value
        try:
            fn(x)
        except ValueError:
            continue
        raise AssertionError("Unexpected success on invalid coordinates")
    report.update(grid_points_per_side=len(pairs),random_motor_pairs_per_side=len(u),worst=worst)
    for j,_ in kin.blocks:
        q=np.zeros(31)
        q[j]=(.8,.8)
        try:
            kin.motors(q)
        except ValueError as exc:
            require("outside rod reach" in str(exc),str(exc))
            continue
        raise AssertionError("Expected unreachable ankle pose")
    report["rejection_cases"]=["nonfinite_joint","nonfinite_motor","motor_wrap","left_unreachable","right_unreachable"]
    return report


def recorded(cfg,path):
    with path.open() as f:
        records=list(csv.DictReader(f))
    u=np.array([[row[name+"_rad"] for name in cfg.motors] for row in records],float)
    q=cfg.kin.joints(u)
    old=(u-cfg.zero)@cfg.inverse.T
    report={"frames":len(q)}
    for side,(j,m) in enumerate(cfg.kin.blocks):
        label=("left","right")[side]
        report[label]=dict(outside_grid=int((abs(q[:,j])>.262).any(1).sum()),
            last_affine_deg=np.degrees(old[-1,j]).tolist(),last_geometry_deg=np.degrees(q[-1,j]).tolist(),
            last_jacobian=cfg.kin.jacobian(q[-1])[m,j].tolist(),
            max_change_deg=np.degrees(abs(q[:,j]-old[:,j]).max(0)).tolist())
    return report


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("release")
    ap.add_argument("--trace",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cfg=Config(args.release)
    result=audit(cfg,args.out)
    if args.trace:
        result["recording"]=recorded(cfg,args.trace)
    (args.out/"linkage.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["worst"],result.get("recording"))
    for side in ("left","right"):
        print(side,{k:v for k,v in result[side].items() if k!="corners"})
