"""Device-free ankle calibration, differential, envelope and trace audit."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bridge import Config, require
from calibration.fit import fit, features


def audit(cfg):
    kin = cfg.kin
    report = {"motor_io": False}
    for side, (j, m) in enumerate(kin.blocks):
        label = ("left", "right")[side]
        coeff, metrics = fit(label)
        points = np.loadtxt(ROOT/"calibration"/f"{label}_ankle.csv", delimiter=",", skiprows=1)
        q = np.zeros((25,31))
        q[:,j] = points[:,:2]
        mapped = kin.motors(q)
        np.testing.assert_allclose(mapped[:,m],features(*points[:,:2].T)@coeff[:,3:].T,atol=1e-12)
        mapped[:,m] = points[:,2:]
        err = kin.joints(mapped)[:,j] - q[:,j]
        report[label] = dict(metrics, inverse_rms_rad=float(np.sqrt(np.mean(err**2))))
    # Include the two transition boundaries, the measured grid and the full joint box.
    p = np.unique(np.r_[np.linspace(-.386,.425,201),-.262,.262,-.087,.087,0,.386])
    r = np.unique(np.r_[np.linspace(-.386,.386,201),-.262,.262,-.087,.087,0])
    pairs = np.stack(np.meshgrid(p,r),axis=-1).reshape(-1,2)
    rng = np.random.default_rng(211)
    worst = dict(condition=0.,position_rad=0.,velocity_rad_s=0.,power_w=0.,derivative=0.)
    for batch in np.array_split(pairs, 45):
        q = rng.uniform(cfg.low,cfg.high,(len(batch),31))
        for j,m in kin.blocks:
            q[:,j] = batch
        v = rng.uniform(-8,8,q.shape)
        x,dx = kin.motors(q,v)
        require(((x>=cfg.motor_low-1e-12)&(x<=cfg.motor_high+1e-12)).all(),"Position envelope")
        back,dback = kin.joints(x,dx)
        J = kin.jacobian(q)
        B = kin.jacobian(x,inverse=True)
        t = rng.uniform(-5,5,q.shape)
        motor_t = np.einsum("nji,nj->ni",B,t)
        power = (motor_t*dx-t*v).sum(1)
        eps = 1.e-7
        for j,m in kin.blocks:
            local = J[:,m,j]
            require((local*np.sign(cfg.forward[m,j])>0).all(),"Non-monotonic ankle map")
            worst["condition"] = max(worst["condition"],float(np.linalg.cond(local).max()))
            for axis in range(j.start,j.stop):
                delta = np.eye(31)[axis]*eps
                fd = (kin.motors(q+delta)-kin.motors(q-delta))/(2*eps)
                worst["derivative"] = max(worst["derivative"],float(abs(fd[:,m]-J[:,m,axis]).max()))
        for name,error in (("position_rad",q-back),("velocity_rad_s",v-dback),("power_w",power)):
            worst[name] = max(worst[name],float(abs(error).max()))
    require(worst["condition"]<2 and worst["position_rad"]<2e-12 and
            worst["velocity_rad_s"]<1e-8 and worst["power_w"]<1e-7 and
            worst["derivative"]<1e-5,"Ankle audit failed")
    report.update(grid_points_per_side=len(pairs),worst=worst)
    m = rng.uniform(cfg.hard_low,cfg.hard_high,(20000,31))
    np.testing.assert_allclose(kin.motors(kin.joints(m)),m,rtol=0,atol=2e-12)
    for fn in (kin.joints,kin.motors):
        for value in (np.nan,np.inf):
            x=np.zeros(31)
            x[4]=value
            try:
                fn(x)
            except ValueError:
                continue
            raise AssertionError("Accepted nonfinite ankle input")
    return report


def trace(cfg, path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    m = np.array([[row[name+"_rad"] for name in cfg.motors] for row in rows],float)
    q = cfg.kin.joints(m)
    old = (m-cfg.zero) @ cfg.inverse.T
    result = {"source":str(path),"frames":len(q)}
    for side,(j,_) in enumerate(cfg.kin.blocks):
        x = np.abs(q[:,j]).max(axis=1)
        result[("left","right")[side]] = dict(
            inside=int((x<=.262).sum()), transition=int(((x>.262)&(x<.386)).sum()),
            affine=int((x>=.386).sum()), max_change_deg=np.degrees(abs(q[:,j]-old[:,j]).max(0)).tolist(),
            final_pitch_roll_deg=np.degrees(q[-1,j]).tolist())
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("release")
    ap.add_argument("--trace",type=Path)
    args=ap.parse_args()
    cfg=Config(args.release)
    result=audit(cfg)
    if args.trace:
        result["recording"]=trace(cfg,args.trace)
    print(json.dumps(result,indent=2,allow_nan=False))
