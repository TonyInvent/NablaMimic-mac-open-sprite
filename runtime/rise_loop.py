"""Closed-loop, device-free rise test with quantized XSoma efforts."""
import argparse
from collections import deque
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np

from bridge import Config, Native, MODES, sample, require
from imu import body_rotation, waist_rotation
from pose_geometry import reconstruct
from xsoma_check import XSomaCheck
from wrist_feedback import WristFeedback
from motion_guard import WaistRollGuard
import standing_window


def feedback(cfg, d):
    w,x,y,z = d.qpos[3:7]
    quat = np.array([z-x,w-y,x+z,-w-y])/np.sqrt(2)
    return np.concatenate((*cfg.kin.motors(d.qpos[7:], d.qvel[6:]),
                           -d.qvel[3:6][::-1], quat))


def limits(cfg, sensor):
    pos,vel = sensor[:31], sensor[31:62]
    speed = np.abs(vel)/cfg.speed
    j = int(speed.argmax())
    margin = np.minimum(pos-cfg.hard_low, cfg.hard_high-pos)
    k = int(margin.argmin())
    return dict(fastest=cfg.motors[j], speed_ratio=float(speed[j]), speed_rad_s=float(vel[j]),
                speed_limit_rad_s=float(cfg.speed[j]), closest=cfg.motors[k],
                hard_margin_rad=float(margin[k]), angle_rad=float(pos[k]),
                limits_rad=[float(cfg.hard_low[k]),float(cfg.hard_high[k])])


def snapshot(cfg, m, d, applied, sensor, effort, step):
    contacts = []
    for c in d.contact:
        if c.dist <= 0:
            contacts.append([m.body(m.geom(g).bodyid[0]).name for g in c.geom])
    j = cfg.joints.index("left_wrist_pitch_joint")
    k = cfg.motors.index("left_wrist_pitch_motor")
    def contribution(mask):
        force=np.zeros(m.nv)
        mj.mj_mulJacTVec(m,d,force,np.where(mask,d.efc_force,0.))
        return float(force[6+j])
    stop=contribution(d.efc_type==int(mj.mjtConstraint.mjCNSTR_LIMIT_JOINT))
    contact=contribution(d.efc_type>=int(mj.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS))
    return dict(step=step, wrist_motor_rad=float(sensor[k]), wrist_motor_rad_s=float(sensor[31+k]),
                target_motor_rad=float(cfg.zero[k]+cfg.forward[k]@applied),
                decoded_joint_nm=float(effort[j]), actuator_joint_nm=float(d.actuator_force[j]),
                joint_stop_nm=stop, contact_nm=contact, contact_pairs=contacts)


def stop_loads(cfg, m, d, result, step):
    # Each scalar hinge limit has a unit-magnitude constraint Jacobian.
    rows = np.flatnonzero(d.efc_type == int(mj.mjtConstraint.mjCNSTR_LIMIT_JOINT))
    for n in rows:
        j=int(d.efc_id[n])-1
        if j<0:
            continue
        item=result["joint_stops"].setdefault(cfg.joints[j],dict(
            first_step=step,active_steps=0,peak_simulated_nm=0.,absolute_impulse_nms=0.))
        tau=abs(float(d.efc_force[n]))
        item["active_steps"]+=1
        item["peak_simulated_nm"]=max(item["peak_simulated_nm"],tau)
        item["absolute_impulse_nms"]+=tau*m.opt.timestep


def split_delays(delays_ns):
    """Return the step of each commit and the fraction spent on its previous command."""
    require(len(delays_ns) in (800,1200,standing_window.V2_TICKS) and
            all(type(t) is int and 0 <= t < 20_000_000 for t in delays_ns),
            "Invalid sub-period delay schedule in integer nanoseconds")
    steps, residuals = zip(*(divmod(t, 2_000_000) for t in delays_ns))
    return steps, [r / 2_000_000 for r in residuals]


def run(cfg, start, delay, encoded=True, *, transport=False, wrist_stop_10ms=False, schedule=None,
        delays_ns=None, xbox_replay=False, runtime_feedback=False, pad_source=None):
    """Replay encoded motor commands in MuJoCo with optional measured CAN timing."""
    require(pad_source is None or xbox_replay, "Virtual controller requires Xbox rollout")
    require(not runtime_feedback or xbox_replay, "Runtime estimator comparison requires Xbox rollout")
    if xbox_replay:
        from feedback_geometry import ModelFeedback
        estimator = ModelFeedback(cfg)
        require(transport and encoded and wrist_stop_10ms and cfg.kin.geometry and
                schedule is None and delays_ns is None, "Xbox rollout requires fixed-delay CAD transport")
        from motion_controller.scenario import scripted
        if pad_source is None:
            pad_source = scripted
    fractions = None
    if delays_ns is not None:
        require(schedule is None and transport and encoded and delay == 0,
                "Measured delays require encoded transport without another schedule")
        schedule, fractions = split_delays(delays_ns)
    from motion_controller.simulation import Scene
    from motion_controller.core import Pad
    scene = Scene(cfg.bundle)
    m = scene.m
    require(m.nu == 31 and abs(m.opt.timestep-.002)<1e-12 and
            [m.actuator(i).name for i in range(31)]==["robot/"+name for name in cfg.joints]
            and np.all(m.actuator_gear[:,0]==1) and not m.actuator_ctrllimited.any()
            and np.allclose(m.actuator_gainprm[:,0],cfg.p['kp']),"Unexpected actuator model")
    axes=[name.replace("_motor","_joint") for name in WristFeedback.names]
    ids=[m.joint("robot/"+name).id for name in axes]
    if wrist_stop_10ms:
        require(transport and encoded and len(set(ids))==4 and np.all(m.jnt_limited[ids])
                and not (m.opt.disableflags & int(mj.mjtDisableBit.mjDSBL_LIMIT))
                and np.allclose(m.jnt_solref[ids],[.020,1.]),"Unexpected wrist stop model")
        # This scene exists for one offline rollout only. Keep joint ranges and damping ratios.
        m.jnt_solref[ids,0]=.010
    d = mj.MjData(m)
    d.qpos[:] = start
    applied = start[7:].copy()
    d.ctrl[:] = applied
    if encoded:
        # Preserve implicit velocity damping in the integrator. The actuator
        # input adds it back so instantaneous force equals decoded effort.
        m.actuator_gainprm[:,0] = 1
        m.actuator_biasprm[:,1:] = 0
        d.ctrl[:] = 0
    mj.mj_forward(m,d)
    history = [applied.copy() for _ in range(delay)]
    require(not transport or encoded,"Transport replay needs encoded targets")
    if schedule is not None:
        require(transport and delay==0 and len(schedule) in (800,1200,standing_window.V2_TICKS) and
                all(type(t) is int and 0<=t<=10 for t in schedule) and
                all(a<10+b for a,b in zip(schedule,schedule[1:])),"Invalid group schedule")
    pending=deque()
    waist_guard=WaistRollGuard(cfg)
    regular = np.array(["ankle_motor" not in name for name in cfg.motors])
    motor_origin = None
    result = dict(model="encoded" if encoded else "bounded_release",delay_ms=2*delay,
                  events=[],passed=False,peak_speed_ratio=0.,min_feedback_margin_rad=1e6,
                  saturations=0,steps=0,first_upright_tick=None,near_limit=[],wrist_effort_clips=0,
                  joint_stops={},final_stationary_ticks=0,waist_adjustments=0,standing_window=[],
                  waist_peak_rad_s=0.,groups_applied=0,
                  wrist_stops={name:dict(solref=m.jnt_solref[j].tolist(),
                                         range_rad=m.jnt_range[j].tolist())
                               for name,j in zip(axes,ids)})
    wrist=WristFeedback(cfg,result)
    if fractions is not None:
        result.update(model="encoded_fractional_effort", powered_authorization=False,
                      delay_ms=None,delays_ms=[t / 1_000_000 for t in delays_ns],
                      extra_pd_saturations=0)
    elif schedule is not None:
        result.update(delay_ms=None,delays_ms=[2*t for t in schedule])
    try:
        with Native(cfg) as ctrl, XSomaCheck(cfg) as pd:
            if xbox_replay:
                result.update(dance_frames=0, walking_ticks=[0, 0], forward_m_s=[[], []],
                              feedback_source="runtime" if runtime_feedback else "scene", entry_checks=[])
            for i in range(3500 if xbox_replay else (standing_window.V2_TICKS if cfg.v2 else 900)):
                state = scene.feedback(d,i==0)
                if state.upright and result["first_upright_tick"] is None:
                    result["first_upright_tick"] = i
                flags = [state.supine,state.upright,state.stationary,state.hip_heel,state.hip_elbow]
                for k in range(10):
                    result["time_s"] = (i*10+k)*.002
                    sensor = feedback(cfg,d)
                    result["waist_peak_rad_s"]=max(result["waist_peak_rad_s"],
                                                   abs(float(sensor[31+waist_guard.motor])))
                    wrist.observe(sensor,result["steps"],result["events"][-1][1] if result["events"] else "STARTUP")
                    snap = limits(cfg,sensor)
                    result["last"] = snap
                    result["peak_speed_ratio"] = max(snap["speed_ratio"],result["peak_speed_ratio"])
                    result["min_feedback_margin_rad"] = min(snap["hard_margin_rad"],result["min_feedback_margin_rad"])
                    if encoded:
                        require(snap["hard_margin_rad"]>=0, "Measured motor hard limit in simulation")
                        require(snap["speed_ratio"]<=1, "Motor overspeed in simulation")
                    if k==0:
                        waist = waist_rotation(body_rotation(sensor[62:]),d.qpos[7:])
                        require(np.max(abs(waist-state.waist))<1e-6,"Waist transform mismatch")
                        if xbox_replay:
                            estimated=estimator.estimate(sensor, i==0)
                            if 1500<=i<=1801 and not result["dance_frames"]:
                                ground={g for contact in d.contact if scene.floor in contact.geom
                                        for g in contact.geom if g!=scene.floor}
                                result["entry_checks"].append(dict(
                                    tick=i, both_feet=ground==scene.feet,
                                    root_speed=float(np.linalg.norm(d.qvel[:3])),
                                    angular_speed=float(np.linalg.norm(d.qvel[3:6])),
                                    scene_still=bool(state.upright and state.stationary),
                                    estimated_still=estimated["stationary"],
                                    estimated_speed=estimated["foot_speed_m_s"]))
                            if runtime_feedback:
                                flags=[estimated[k] for k in ("supine","upright","stationary","hip_heel","hip_elbow")]
                        pad=pad_source(i) if xbox_replay else Pad()
                        out=ctrl.step(sample(sensor,waist,applied,flags,pad,i,i/50))
                        mode=MODES[int(out.mode)]
                        if not result["events"] or result["events"][-1][1]!=mode:
                            result["events"].append([i,mode])
                        if mode=="VELOCITY" and flags[1] and flags[2] and not any(out.command):
                            result["final_stationary_ticks"]+=1
                        else:
                            result["final_stationary_ticks"]=0
                        if xbox_replay:
                            if mode=="DANCE":
                                result["dance_frames"]+=1
                            if mode=="VELOCITY" and out.command[0]>0:
                                result["walking_ticks"][int(i>=2610)]+=1
                            if 950<=i<1000 or 3150<=i<3200:
                                result["forward_m_s"][int(i>=2610)].append(float(state.root[:2,0]@d.qvel[:2]))
                            require(mode=="RISE" or d.qpos[2]>=.33,"Low root after rise")
                        elif (mode=="VELOCITY" and i-result["events"][-1][0]>=standing_window.WAIT_TICKS
                              and standing_window.observe(result["standing_window"],
                                  i-result["events"][-1][0],state.upright,state.stationary,out.command)):
                            if wrist_stop_10ms:
                                require([v for _,v in result["events"]]==["RISE","TRANSFER","VELOCITY"]
                                        and not any(out.command),"Incomplete rise to stationary handoff")
                            result["passed"]=result["min_feedback_margin_rad"]>=0 and result["peak_speed_ratio"]<=1
                            result["reason"]="Stable handoff" if result["passed"] else "Envelope exceeded"
                            return result
                    elif not transport:
                        out=ctrl.inner(sensor,i/50+k*.002)
                    if transport:
                        if k==0:
                            require(schedule is None or i<len(schedule),"Measured trace exhausted")
                            lag=delay if schedule is None else schedule[i]
                            target=waist_guard.apply(sensor,np.array(out.bounded),mode)
                            result["waist_adjustments"]=waist_guard.adjustments
                            cfg.check_preview(target, sensor[:31])
                            pending.append((result["steps"]+lag,target))
                        refresh=bool(pending and pending[0][0]==result["steps"])
                        if refresh:
                            old_target=applied
                            _,applied=pending.popleft()
                            result["groups_applied"]+=1
                    else:
                        history.append(np.asarray(out.bounded).copy())
                        applied=history.pop(0)
                    if encoded:
                        jac=cfg.kin.jacobian(d.qpos[7:])
                        effort,metrics=pd.simulation_step(sensor,applied,jac)
                        if transport:
                            # Keep the 50 Hz policy target between commits. Re-evaluate
                            # ankle efforts at 500 Hz and hold each other motor's PD
                            # coefficients and offset until the next group refresh.
                            inv=cfg.kin.jacobian(sensor[:31],inverse=True)
                            motor_effort=inv.T@effort
                            # Approximate a within-step change by weighting two efforts
                            # evaluated at the same state. Preserve the previous motor
                            # gains until the switch and refresh the ankle PD each step.
                            fraction=fractions[i] if refresh and fractions is not None else 0.
                            if fraction:
                                old_effort,old_metrics=pd.simulation_step(sensor,old_target)
                                before=inv.T@old_effort
                                if motor_origin is not None:
                                    delta0=sensor[:62]-motor_origin[:62]
                                    old_hold=motor_tau-gains[0]*delta0[:31]-gains[1]*delta0[31:]
                                    before[regular]=old_hold[regular]
                            if motor_origin is None or refresh:
                                motor_origin=sensor.copy()
                                motor_tau=motor_effort.copy()
                                gains=metrics[4:6].copy()
                            delta=sensor[:62]-motor_origin[:62]
                            held=motor_tau-gains[0]*delta[:31]-gains[1]*delta[31:]
                            motor_effort[regular]=held[regular]
                            if fraction:
                                motor_effort=fraction*before+(1-fraction)*motor_effort
                                metrics[5]=fraction*old_metrics[5]+(1-fraction)*metrics[5]
                                # Count the extra PD evaluation separately from ordinary steps.
                                result["extra_pd_saturations"]+=int((old_metrics[3]-metrics[3]).sum())
                                metrics[3]=old_metrics[3]
                            effort=jac.T@motor_effort
                        result["saturations"]=int(metrics[3].sum())-result.get("extra_pd_saturations",0)
                        damp=(jac**2).T@metrics[5]
                        m.actuator_biasprm[:,2]=-damp
                        d.ctrl[:]=effort+damp*d.qvel[6:]
                    else:
                        d.ctrl[:]=applied
                    mj.mj_step(m,d)
                    stop_loads(cfg,m,d,result,result["steps"])
                    if encoded:
                        if abs(d.actuator_force[19]-effort[19])>1e-6:
                            result["wrist_effort_clips"]+=1
                        if snap["hard_margin_rad"]<.06 or result["steps"]%50==0:
                            result["near_limit"].append(snapshot(cfg,m,d,applied,sensor,effort,result["steps"]))
                            result["near_limit"]=result["near_limit"][-12:]
                    result["steps"]+=1
                    require(not any(w.number for w in d.warning),"Physics warning")
            if xbox_replay:
                require([v for _,v in result["events"]]==["RISE","TRANSFER","VELOCITY","DANCE","TRANSFER","VELOCITY"]
                        and result["dance_frames"]==960 and min(result["walking_ticks"])>0,
                        "Incomplete walking and dance sequence")
                result["forward_m_s"]=[float(np.mean(x)) for x in result["forward_m_s"]]
                require(min(result["forward_m_s"])>0 and result["final_stationary_ticks"]>=20,
                        "Walk or final balance failed")
                result.update(passed=True,reason="Completed Xbox sequence")
            else:
                result["reason"]="Handoff not observed"
    except (ValueError,RuntimeError) as exc:
        result["reason"]=str(exc)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release")
    parser.add_argument("capture",type=Path)
    parser.add_argument("--report",type=Path,required=True)
    args=parser.parse_args()
    require(mj.__version__=="3.17.0","Expected release MuJoCo version")
    cfg=Config(args.release)
    from motion_controller.simulation import Scene
    scene=Scene(cfg.bundle)
    report=json.loads((args.capture/"report.json").read_text())
    require(report["capture_passed"] and report["disabled_observed"]==31,"Missing disabled capture")
    rows=np.loadtxt(args.capture/"state.csv",delimiter=",",skiprows=1)
    require(rows.shape==(401,75) and np.isfinite(rows).all(),"Invalid feedback capture")
    row=rows[-1]
    pose=reconstruct(scene,cfg.kin.joints(row[3:34]),body_rotation(row[65:72])).qpos.copy()
    results=dict(scope="simulation_only",motor_io=False,assumptions=[
        "Flat floor inferred from lowest collision shape","Zero initial speed",
        "Ideal model contacts and base velocity","Fixed delay on bounded 500 Hz setpoints",
        "No communication loss or drive dynamics"],threads=int(os.getenv("NABLA_RISE_THREADS","1")),cases=[])
    for label,start in (("captured",pose),("reference",scene.starts[0])):
        for encoded,delay in ((True,0),(True,3),(True,5),(False,0)):
            case=run(cfg,start,delay,encoded)
            case["start"]=label
            results["cases"].append(case)
            print(label,case["model"],case["delay_ms"],case["reason"],case["time_s"],case["events"],
                  case["last"]["fastest"],round(case["peak_speed_ratio"],3),
                  case["last"]["closest"],round(case["min_feedback_margin_rad"],5),flush=True)
    results["passed"]=all(c["passed"] for c in results["cases"] if c["model"]=="encoded")
    args.report.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    if not results["passed"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()
