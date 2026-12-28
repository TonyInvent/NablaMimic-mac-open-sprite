"""Compare a successful simulated rise to the physical feedback envelope.

Only the 50 Hz states are recorded. Each intermediate sequence is a separate
20 ms MuJoCo reconstruction, anchored to the recorded state on every tick.
This test has no drive interface and never changes the hardware limits.
"""
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import Config, require


def windows(excess, hz):
    starts, ends = np.flatnonzero(np.diff(np.r_[False, excess > 0, False])).reshape(-1, 2).T
    return [dict(start_s=int(a)/hz, end_exclusive_s=int(b)/hz,
                 peak_excess=float(np.max(excess[a:b]))) for a,b in zip(starts, ends)]


def audit(cfg, q, dq, hz):
    pos, velocity = cfg.kin.motors(q, dq)
    excess = np.maximum(cfg.hard_low-pos, pos-cfg.hard_high)
    overspeed = np.abs(velocity)-cfg.speed
    return dict(samples=len(q), hz=hz,
                hard_excess_rad={name: windows(x,hz) for name,x in zip(cfg.motors,excess.T) if x.max()>0},
                speed_excess_rad_s={name: windows(x,hz) for name,x in zip(cfg.motors,overspeed.T) if x.max()>0})


def test_rise(cfg):
    from motion_controller.core import Controller, Models
    from motion_controller.simulation import Scene
    require(mj.__version__=="3.17.0","Unexpected physics version")
    m=Scene(cfg.bundle).m
    require(abs(m.opt.timestep-.002)<1e-12 and
            [m.joint(i+1).name for i in range(31)]==["robot/"+name for name in cfg.joints],
            "Wrong model order or step")
    with np.load(cfg.bundle/"replay.npz",allow_pickle=False) as archive:
        z=dict(archive)
    count=cfg.transfer_tick
    require(np.all(z["mode"][:count]=="RISE") and z["mode"][count]=="TRANSFER",
            "Unexpected recording")
    ctrl=Controller(Models(cfg.bundle))
    require(ctrl.mode=="RISE" and np.array_equal(m.actuator_gainprm[:,0],cfg.p["kp"])
            and np.array_equal(-m.actuator_biasprm[:,2],cfg.p["kd"]),"Release gain mismatch")
    d=mj.MjData(m)
    q=np.empty((count*10,31))
    dq=np.empty_like(q)
    errors=[]
    for i in range(count):
        mj.mj_resetData(m,d)
        d.qpos[:]=z["qpos"][i]
        d.qvel[:]=z["qvel"][i]
        for k in range(10):
            q[10*i+k]=d.qpos[7:]
            dq[10*i+k]=d.qvel[6:]
            d.ctrl[:]=ctrl.inner(z["target"][i],d.qpos[7:],d.qvel[6:])
            mj.mj_step(m,d)
        require(not any(w.number for w in d.warning),"Integration warning")
        errors.append(float(np.max(abs(d.qpos[7:]-z["qpos"][i+1,7:]))))
    require(np.isfinite(q).all() and np.isfinite(dq).all() and
            np.array_equal(q[::10],z["qpos"][:count,7:]) and
            np.array_equal(dq[::10],z["qvel"][:count,6:]),"Invalid reconstruction")
    recorded=audit(cfg,q[::10],dq[::10],50)
    estimated=audit(cfg,q,dq,500)
    passed=all(not r["hard_excess_rad"] and not r["speed_excess_rad_s"] for r in (recorded,estimated))
    return dict(scope="release simulation only",motor_io=False,hardware_qualification=False,
                gain_match=True,feedback_within_limits=passed,recorded=recorded,
                reconstructed=estimated,max_next_tick_joint_disagreement_rad=max(errors))


if __name__=="__main__":
    result=test_rise(Config(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,allow_nan=False))
    if not result["feedback_within_limits"]:
        raise SystemExit(2)
