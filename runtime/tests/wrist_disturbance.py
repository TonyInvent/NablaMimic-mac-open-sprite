"""Replay a brief external wrist moment during walking in MuJoCo only."""
from collections import deque
from copy import copy, deepcopy
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

from wrist_isolation import Config, advance, body_rotation, reconstruct, require


def pulse(cfg,scene,source,controller,history,j,amplitude,scripted):
    m,d=scene.m,copy(source)
    actor=deepcopy(controller,{id(controller.models):controller.models})
    queue=deepcopy(history)
    name=cfg.joints[j].replace("_joint","_motor")
    k=cfg.motors.index(name)
    scale=cfg.forward[k,j]
    require(abs(scale)==1 and np.count_nonzero(cfg.forward[k])==1 and
            np.count_nonzero(cfg.forward[:,j])==1,"Unexpected transmission")
    joint=m.joint("robot/"+cfg.joints[j])
    qidx=int(joint.qposadr[0])
    vidx=int(joint.dofadr[0])
    peak=excess=speed=0.
    first=None
    for tick in range(50):
        state=scene.feedback(d,False)
        cmd=actor.step((925+tick)/50,state,scripted(925+tick),d.ctrl)
        target=np.clip(actor.inner(cmd,state.q,state.dq),cfg.low,cfg.high)
        cfg.check_preview(target)
        for sub in range(10):
            t=(10*tick+sub)*.002
            d.qfrc_applied[vidx]=amplitude*np.sin(np.pi*t/.2)**2 if t<.2 else 0.
            queue.append(target)
            d.ctrl[:]=queue.popleft()
            mj.mj_step(m,d)
            require(not any(w.number for w in d.warning),"Physics warning")
            pos=cfg.zero[k]+scale*d.qpos[qidx]
            load=abs(d.actuator_force[j]/scale)
            peak=max(peak,load)
            speed=max(speed,abs(d.qvel[vidx]))
            margin=max(cfg.hard_low[k]-pos,pos-cfg.hard_high[k])
            if margin>0 and first is None:
                first=dict(time_s=t+.002,position_rad=float(pos),actuator_abs_nm=float(load))
            excess=max(excess,margin)
    return dict(axis=name,pulse_nm=amplitude,peak_actuator_nm=float(peak),
                rated_nm=float(cfg.rated_torque[k]),speed_ratio=float(speed/cfg.speed[k]),
                max_excess_rad=float(excess),first_crossing=first)


def run(cfg,folder):
    from motion_controller.core import Models,Controller
    from motion_controller.simulation import Scene
    from motion_controller.scenario import scripted

    scene=Scene(cfg.bundle)
    m=scene.m
    require(m.opt.timestep==.002 and [m.actuator(i).name for i in range(m.nu)]==
            ["robot/"+name for name in cfg.joints],"Unexpected model")
    row=np.loadtxt(folder/"state.csv",delimiter=",",skiprows=1)[-1]
    d=mj.MjData(m)
    d.qpos[:]=reconstruct(scene,cfg.kin.joints(row[3:34]),body_rotation(row[65:72])).qpos
    d.ctrl[:]=d.qpos[7:]
    mj.mj_forward(m,d)
    actor=Controller(Models(cfg.bundle))
    queue=deque(d.ctrl.copy() for _ in range(6))
    for i in range(925):
        advance(cfg,scene,d,actor,queue,i,scripted(i),[])
    require(actor.mode=="VELOCITY" and actor.pad.cmd[0]>.2 and
            np.linalg.norm(d.qvel[:2])>.15,"Missing walking checkpoint")
    axes=[j for j,n in enumerate(cfg.joints) if "_wrist_" in n]
    ends=[j for j in axes if "_yaw_" not in cfg.joints[j]]
    require(len(axes)==6 and len(ends)==4 and np.all(m.actuator_forcelimited[ends]) and
            np.allclose(m.actuator_forcerange[ends],[-.03,.03]),"Unexpected model wrist caps")
    cases=[]
    # Compare identical walking states. Only vary the disturbed actuator's force cap.
    for j in axes:
        original=m.actuator_forcerange[j].copy()
        try:
            for cap in ([.03,2.7,3.] if j in ends else [float(original[1])]):
                m.actuator_forcerange[j]=[-cap,cap]
                for amplitude in (0.,-.6,.6,-1.2,1.2,-2.4,2.4):
                    row=pulse(cfg,scene,d,actor,queue,j,amplitude,scripted)
                    row.update(model_cap_nm=cap,release_cap=bool(cap==original[1]))
                    cases.append(row)
        finally:
            m.actuator_forcerange[j]=original
    require(len(cases)==98,"Incomplete wrist sweep")
    return dict(motor_io=False,authorization=False,delay_ms=12,duration_s=1,pulse_s=.2,
                description="Squared sine external joint moment during scripted walking",
                limitations=["Simulated actuator force only. No CAN feedback or drive firmware.",
                             "No human or collision model. No protective shutdown in simulation."],
                cases=cases)


if __name__=="__main__":
    result=run(Config(sys.argv[1]),Path(sys.argv[2]))
    Path(sys.argv[3]).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("Completed",len(result["cases"]),"simulated wrist disturbances and controls")
