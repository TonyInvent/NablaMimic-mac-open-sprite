"""Counterfactual wrist contact study for MuJoCo only. Never grants admission."""
from collections import deque
import ctypes as ct
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bridge import Config, HERE, MODES, Native, require, sample
from imu import body_rotation, waist_rotation
from rise_loop import feedback, reconstruct
from wrist_feedback import WristFeedback


class Plant:
    def __init__(self,cfg):
        self.lib=lib=ct.CDLL(str(HERE/"build/wrist_plant.so"))
        a=ct.c_void_p
        lib.plant_new.argtypes=[ct.c_char_p,a,a]
        lib.plant_new.restype=a
        lib.plant_delete.argtypes=[a]
        lib.plant_delete.restype=None
        lib.plant_error.restype=ct.c_char_p
        lib.plant_forces.argtypes=[a,a,a,a]
        lib.plant_forces.restype=ct.c_int
        kp,kd=[np.ascontiguousarray(cfg.p[n],dtype=float) for n in ("kp","kd")]
        self.ptr=lib.plant_new(bytes(HERE/"hardware"),kp.ctypes.data,kd.ctypes.data)
        require(self.ptr,lib.plant_error().decode())
        self.out=np.zeros((5,31))

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.lib.plant_delete(self.ptr)

    def forces(self,x,target):
        require(x.shape==(69,) and target.shape==(31,) and all(
            a.dtype==np.float64 and a.flags.c_contiguous and np.isfinite(a).all()
            for a in (x,target)),"Invalid plant input")
        if self.lib.plant_forces(self.ptr,x.ctypes.data,target.ctypes.data,self.out.ctypes.data):
            raise RuntimeError(self.lib.plant_error().decode())
        return self.out


def rollout(cfg,start,delay,response,wrist_cap,slow_waist=False,*,schedule=None):
    from motion_controller.core import Pad
    from motion_controller.simulation import Scene
    model=Scene(cfg.bundle)
    m=model.m
    require(m.nu==31 and abs(m.opt.timestep-.002)<1e-12 and
            [m.actuator(i).name for i in range(31)]==["robot/"+n for n in cfg.joints]
            and np.all(m.actuator_gear[:,0]==1) and not m.actuator_ctrllimited.any()
            and np.allclose(m.actuator_gainprm[:,0],cfg.p["kp"]),"Unexpected model")
    m.actuator_gainprm[:,0]=1
    m.actuator_biasprm[:,1:]=0
    d=mj.MjData(m)
    d.qpos[:]=start
    mj.mj_forward(m,d)
    applied=start[7:].copy()
    if schedule is not None:
        require(delay==0 and response=="support" and len(schedule)==400 and
                all(type(t) is int and 0<=t<=10 for t in schedule),"Invalid replay schedule")
    queue=deque()
    regular=np.array(["ankle_motor" not in n for n in cfg.motors])
    wrist=np.array([n in WristFeedback.names for n in cfg.motors])
    require(wrist.sum()==4 and np.all(regular[wrist]),"Wrist mapping")
    isolated=np.zeros(31,dtype=bool)
    joint_ids=np.flatnonzero(np.any(cfg.forward[wrist]!=0,axis=0))
    require(len(joint_ids)==4 and np.all(m.actuator_forcelimited[joint_ids]) and
            np.allclose(m.actuator_forcerange[joint_ids],[-.03,.03]),"Unexpected wrist model")
    # Sensitivity study only. The true motor response is unknown.
    m.actuator_forcerange[joint_ids]=[-wrist_cap,wrist_cap]
    waist_axis=cfg.joints.index("waist_roll_joint")
    waist_motor=cfg.motors.index("waist_roll_motor")
    require(cfg.forward[waist_motor,waist_axis]==1,"Unexpected waist mapping")
    slow_at=.8*cfg.speed[waist_motor]
    report=dict(response=response,wrist_cap_nm=wrist_cap,delay_ms=delay*2,settled=False,contacts={},events=[],
                waist_shaping=slow_waist,shaped_frames=0,peak_waist_rad_s=0.,
                min_target_margin_rad=1e6,reason="No handoff",peak_held_ratio=0.)
    if schedule is not None:
        report.update(delay_ms=None,reason="End of measured trace")
    try:
        with Native(cfg) as ctrl, Plant(cfg) as plant:
            for step in range(9000 if schedule is None else 10*len(schedule)):
                report["time_s"]=step*.002
                x=feedback(cfg,d)
                speed=float(x[31+waist_motor])
                report["peak_waist_rad_s"]=max(report["peak_waist_rad_s"],abs(speed))
                excess=np.maximum(cfg.hard_low-x[:31],x[:31]-cfg.hard_high)
                violation=excess>0
                bad=(violation & ~wrist) | (abs(x[31:62])>cfg.speed)
                if bad.any():
                    report["fault"]={cfg.motors[j]:dict(position_rad=float(x[j]),
                        limit_rad=[cfg.hard_low[j],cfg.hard_high[j]],speed_rad_s=float(x[31+j]),
                        speed_limit_rad_s=cfg.speed[j]) for j in np.flatnonzero(bad)}
                    raise ValueError("Other feedback violation "+str(np.array(cfg.motors)[bad]))
                for j in np.flatnonzero(violation):
                    s=report["contacts"].setdefault(cfg.motors[j],dict(first_s=step*.002,
                        first_rad=float(x[j]),peak_excess_rad=0.,samples=0,peak_abs_pd_request_nm=0.,
                        peak_abs_applied_nm=0.))
                    s["peak_excess_rad"]=max(s["peak_excess_rad"],float(excess[j]))
                    s["samples"]+=1
                    s["last_s"]=step*.002
                tick,k=divmod(step,10)
                if not k:
                    state=model.feedback(d,step==0)
                    flags=[state.supine,state.upright,state.stationary,state.hip_heel,state.hip_elbow]
                    waist=waist_rotation(body_rotation(x[62:]),d.qpos[7:])
                    out=ctrl.step(sample(x,waist,applied,flags,Pad(),tick,tick/50))
                    mode=MODES[int(out.mode)]
                    if not report["events"] or mode!=report["events"][-1][1]:
                        report["events"].append([tick,mode])
                    if mode=="VELOCITY" and tick-report["events"][-1][0]>=100:
                        require(state.upright and state.stationary,"Unsettled handoff")
                        report.update(settled=True,reason="Settled in model")
                        break
                    target=np.array(out.bounded)
                    if slow_waist and mode=="RISE" and abs(speed)>slow_at:
                        # Evaluate the existing hip/knee correction on the independent waist axis.
                        j=waist_axis
                        center=d.qpos[7+j]+cfg.p["kd"][j]/cfg.p["kp"][j]*speed
                        width=min(26.,cfg.p["effort"][j])/cfg.p["kp"][j]
                        adjust=np.clip((speed-np.copysign(slow_at,speed))*cfg.p["gains"][6],-.29,.29)
                        target[j]=np.clip(np.clip(out.inner[j]-adjust,center-width,center+width),
                                          cfg.low[j],cfg.high[j])
                        report["shaped_frames"]+=1
                    cfg.check_preview(target)
                    queue.append((step+(delay if schedule is None else schedule[tick]),target))
                refresh=queue[0][0]==step if queue else False
                if refresh:
                    _,applied=queue.popleft()
                tau,kp,kd,margin,caps=plant.forces(x,applied)
                report["min_target_margin_rad"]=min(report["min_target_margin_rad"],float(margin.min()))
                if not step or refresh:
                    origin=x.copy()
                    held=plant.out[:3].copy()
                    # Apply the hypothesized response only on a 50 Hz group refresh.
                    if response=="latch":
                        isolated |= violation
                    elif response=="release":
                        isolated |= violation
                        isolated &= (x[:31]<cfg.motor_low)|(x[:31]>cfg.motor_high)
                    if isolated.any():
                        held[:,isolated]=0
                        for j in np.flatnonzero(isolated):
                            report["contacts"][cfg.motors[j]].setdefault("unload_s",step*.002)
                dx=x-origin
                motor=tau.copy()
                motor[regular]=(held[0]-held[1]*dx[:31]-held[2]*dx[31:62])[regular]
                report["peak_held_ratio"]=max(report["peak_held_ratio"],float((abs(motor)/caps).max()))
                for j in np.flatnonzero(violation):
                    s=report["contacts"][cfg.motors[j]]
                    s["peak_abs_pd_request_nm"]=max(s["peak_abs_pd_request_nm"],float(abs(motor[j])))
                damping=(cfg.kin.jacobian(d.qpos[7:])**2).T@np.where(regular,held[2],kd)
                m.actuator_biasprm[:,2]=-damping
                d.ctrl[:]=cfg.kin.jacobian(d.qpos[7:]).T@motor+damping*d.qvel[6:]
                mj.mj_step(m,d)
                for j in np.flatnonzero(violation):
                    s=report["contacts"][cfg.motors[j]]
                    joint=int(np.argmax(abs(cfg.forward[j])))
                    s["peak_abs_applied_nm"]=max(s["peak_abs_applied_nm"],float(abs(d.actuator_force[joint])))
                require(not any(w.number for w in d.warning),"MuJoCo warning")
    except (ValueError,RuntimeError) as exc:
        report["reason"]=str(exc)
    return report


if __name__=="__main__":
    release,capture,destination,cap,study=sys.argv[1:]
    require(study in ("baseline","slow"),"Unknown study")
    cap=float(cap)
    require(cap in (.03,2.7,3.),"Unknown sensitivity case")
    cfg=Config(release)
    from motion_controller.simulation import Scene
    x=np.loadtxt(Path(capture)/"state.csv",delimiter=",",skiprows=1)[-1,3:72]
    initial=reconstruct(Scene(cfg.bundle),cfg.kin.joints(x[:31]),body_rotation(x[62:])).qpos.copy()
    with Path(destination).open("x") as f:
        responses=("support","latch","release") if study=="baseline" else ("support","release")
        for response in responses:
            for delay in (0,3,6,10):
                row=rollout(cfg,initial,delay,response,cap,study=="slow")
                print(json.dumps(row,allow_nan=False),file=f,flush=True)
                print(response,delay*2,row["time_s"],row["reason"],flush=True)
