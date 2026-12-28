"""Compare loss of wrist torque and loss of all drive torque in MuJoCo only."""
import argparse
from collections import deque
from copy import copy, deepcopy
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import Config, require
from imu import body_rotation
from pose_geometry import reconstruct


def wrist_load(scene, d):
    force = np.empty(6)
    total = 0.
    for i, c in enumerate(d.contact):
        if scene.floor not in c.geom:
            continue
        g = next(int(g) for g in c.geom if g != scene.floor)
        name = scene.m.body(scene.m.geom(g).bodyid[0]).name
        if name.startswith("robot/left_wrist_"):
            mj.mj_contactForce(scene.m, d, i, force)
            total += float(force[0])
    return total


def advance(cfg, scene, d, controller, queue, tick, pad, off):
    state = scene.feedback(d, tick == 0)
    cmd = controller.step(tick/50, state, pad, d.ctrl)
    target = np.clip(controller.inner(cmd, state.q, state.dq), cfg.low, cfg.high)
    cfg.check_preview(target)
    for _ in range(10):
        queue.append(target)
        d.ctrl[:] = queue.popleft()
        mj.mj_step(scene.m, d)
        require(not any(w.number for w in d.warning), "Physics warning")
        if off:
            require(not np.any(d.actuator_force[off]), "Fault injection failed")


def branch(cfg, scene, source, original, history, tick, phase, fault):
    from motion_controller.core import Pad

    m = scene.m
    d = copy(source)
    ctrl = deepcopy(original, {id(original.models): original.models})
    queue = deepcopy(history)
    wrists = [i for i,n in enumerate(cfg.joints) if n.endswith(("wrist_pitch_joint","wrist_roll_joint"))]
    motors = [cfg.motors.index(cfg.joints[i].replace("_joint","_motor")) for i in wrists]
    require(len(motors)==4 and all(abs(cfg.forward[k,j])==1 for k,j in zip(motors,wrists)),
            "Wrist map mismatch")
    if fault == "all":
        off = list(range(m.nu))
    elif fault in ("left_pitch","left_roll","right_pitch","right_roll"):
        side,axis=fault.split("_")
        off=[cfg.joints.index(f"{side}_wrist_{axis}_joint")]
        k=cfg.motors.index(f"{side}_wrist_{axis}_motor")
        require(np.count_nonzero(cfg.forward[k])==1 and np.count_nonzero(cfg.forward[:,off[0]])==1,
                "Single-axis drive loss requires an independent wrist transmission")
    elif fault in ("left","left_damping"):
        off = [i for i in wrists if cfg.joints[i].startswith("left_")]
    elif fault == "both":
        off = wrists
    elif fault=="nominal":
        off = []
    else:
        raise ValueError("Unknown simulated drive loss")
    gain, bias = m.actuator_gainprm.copy(), m.actuator_biasprm.copy()
    result = dict(phase=phase, fault=fault, tick=tick, disabled=[cfg.joints[i] for i in off],
                  initial_wrist_load_N=wrist_load(scene,d), initial_command=ctrl.pad.cmd.tolist(),
                  initial_speed_m_s=float(np.linalg.norm(d.qvel[:2])), settled=False,
                  min_height_m=float(d.qpos[2]), first_other_fault=None, ever_upright=False,
                  max_wrist_excess_rad=0., max_still_frames=0, non_foot_contact=False)
    still = 0
    try:
        # Remove drive force completely, leaving the model's passive mechanics intact.
        m.actuator_gainprm[off] = 0
        m.actuator_biasprm[off] = 0
        if fault=="left_damping":
            # Hypothetical viscous damping only. Requires a functioning drive and velocity signal.
            m.actuator_biasprm[off,2] = bias[off,2]
            result["disabled"]=[]
            result["damped"]=[cfg.joints[i] for i in off]
        for i in range(tick, 780 if phase=="rise" else tick+250):
            if fault == "all":
                for _ in range(10):
                    mj.mj_step(m,d)
                    require(not np.any(d.actuator_force), "Nonzero drive torque")
            else:
                advance(cfg,scene,d,ctrl,queue,i,Pad(),[] if fault=="left_damping" else off)
            state=scene.feedback(d,False)
            t=(i-tick+1)/50
            result.update(elapsed_s=t, min_height_m=min(result["min_height_m"],float(d.qpos[2])),
                          final_speed_m_s=float(np.linalg.norm(d.qvel[:2])),
                          ever_upright=bool(result["ever_upright"] or state.upright))
            q,v=cfg.kin.motors(state.q,state.dq)
            result["max_wrist_excess_rad"]=max(result["max_wrist_excess_rad"],
                float(np.maximum(cfg.hard_low[motors]-q[motors],q[motors]-cfg.hard_high[motors]).max()))
            failed=(q<cfg.hard_low)|(q>cfg.hard_high)
            failed[motors]=False
            failed |= abs(v)>cfg.speed
            if result["first_other_fault"] is None and failed.any():
                result["first_other_fault"]=dict(time_s=t, axes=[cfg.motors[j] for j in np.flatnonzero(failed)])
            if phase!="rise" and any(scene.floor in c.geom and not set(c.geom).intersection(scene.feet)
                                     for c in d.contact):
                result["non_foot_contact"]=True
            if phase!="rise" and (d.qpos[2]<.33 or state.root[2,2]<.8 or result["non_foot_contact"]):
                result["lost_balance_s"]=t
                break
            still = still+1 if state.stationary and state.upright else 0
            result["max_still_frames"]=max(result["max_still_frames"],still)
        result["settled"]=bool(still>=50 and ctrl.mode=="VELOCITY" and not ctrl.pad.cmd.any())
        result["final_stationary_frames"]=still
    except RuntimeError as exc:
        result["error"]=str(exc)
    finally:
        m.actuator_gainprm[:]=gain
        m.actuator_biasprm[:]=bias
    return result


def study(cfg, models, initial, delay, single_drive=False):
    from motion_controller.core import Controller
    from motion_controller.simulation import Scene
    from motion_controller.scenario import scripted

    scene=Scene(cfg.bundle)
    m=scene.m
    require(m.opt.timestep==.002 and [m.actuator(i).name for i in range(m.nu)]==
            ["robot/"+j for j in cfg.joints], "Unexpected actuator model")
    d=mj.MjData(m)
    d.qpos[:]=initial
    d.ctrl[:]=initial[7:]
    cfg.check_preview(d.ctrl)
    mj.mj_forward(m,d)
    ctrl=Controller(models)
    queue=deque(d.ctrl.copy() for _ in range(delay))
    cases=[]
    faults=(("nominal","left_pitch","left_roll","right_pitch","right_roll","all")
            if single_drive else ("nominal","left","left_damping","both","all"))
    for tick in range(926):
        phase=None
        if not cases and 155<=tick<=225 and wrist_load(scene,d)>10:
            phase="rise"
        elif tick==680:
            phase="stand"
            require(scene.feedback(d,False).stationary and ctrl.mode=="VELOCITY","No stationary entry")
        elif tick==925:
            phase="walk"
            require(ctrl.mode=="VELOCITY" and ctrl.pad.cmd[0]>.2 and np.linalg.norm(d.qvel[:2])>.15,
                    "No walking entry")
        if phase:
            for fault in faults:
                case=branch(cfg,scene,d,ctrl,queue,tick,phase,fault)
                case["delay_ms"]=2*delay
                cases.append(case)
                print(2*delay,phase,fault,case["settled"],case.get("error",""),
                      case.get("lost_balance_s",""),case["first_other_fault"],flush=True)
        advance(cfg,scene,d,ctrl,queue,tick,scripted(tick),[])
    require(len(cases)==3*len(faults),"No loaded wrist checkpoint")
    return cases


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("release")
    p.add_argument("capture",type=Path)
    p.add_argument("report",type=Path)
    p.add_argument("--single-drive",action="store_true")
    a=p.parse_args()
    cfg=Config(a.release)
    from motion_controller.core import Models
    from motion_controller.simulation import Scene
    require(mj.__version__=="3.17.0","Unexpected MuJoCo version")
    info=json.loads((a.capture/"report.json").read_text())
    require(info["capture_passed"] and info["disabled_observed"]==31,"Invalid capture")
    row=np.loadtxt(a.capture/"state.csv",delimiter=",",skiprows=1)[-1]
    initial=reconstruct(Scene(cfg.bundle),cfg.kin.joints(row[3:34]),body_rotation(row[65:72])).qpos.copy()
    models=Models(cfg.bundle)
    report=dict(scope="MuJoCo only",motor_io=False,authorization=False,
                criteria="One final second stationary and upright with zero velocity command",
                limitations=["Release actuators and ideal feedback, no CAN or hardware power switching",
                             "Wrist pitch and roll positions monitored without shutting down the simulation",
                             "Other feedback faults observed at policy rate, no simulated protective shutdown",
                             "No simulated encoder loss, lockup, overheating or bus failure"],cases=[])
    for delay in (0,6,10):
        report["cases"].extend(study(cfg,models,initial,delay,a.single_drive))
        a.report.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
