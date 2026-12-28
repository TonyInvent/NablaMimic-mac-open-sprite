"""Offline rise comparisons on the release model. Never connects to a drive."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from bridge import Config, require
from imu import body_rotation
from pose_geometry import reconstruct

ARM = slice(14,28)
GROUPS = dict(shoulder_pitch=[14,21], shoulder_roll=[15,22], shoulder_yaw=[16,23],
              elbow=[17,24], wrists=[18,19,20,25,26,27])


def run(cfg, models, initial, variation):
    from motion_controller.simulation import Scene
    from motion_controller.core import Controller, Pad
    scene = Scene(cfg.bundle)
    m = scene.m
    require(m.nu==31 and abs(m.opt.timestep-.002)<1e-12 and
            [m.actuator(i).name for i in range(31)]==["robot/"+j for j in cfg.joints],
            "Unexpected actuator order or timestep")
    require(np.allclose(m.actuator_gainprm[:,0],cfg.p["kp"]) and
            np.allclose(m.actuator_biasprm[:,2],-cfg.p["kd"]), "Model PD mismatch")
    # Keep the release target shaper unchanged. Modify only simulated arm actuators.
    if variation in ("arm_kp","arm_pd","arm_pd_caps") or variation in GROUPS:
        group = GROUPS.get(variation,ARM)
        m.actuator_gainprm[group,0] = cfg.kp[group]
        m.actuator_biasprm[group,1] = -cfg.kp[group]
    if variation in ("arm_pd","arm_pd_caps"):
        m.actuator_biasprm[ARM,2] = -cfg.kd[ARM]
    if variation in ("arm_pd_caps","caps_only"):
        for j in range(14,28):
            ids = np.flatnonzero(cfg.forward[:,j])
            require(len(ids)==1 and abs(cfg.forward[ids[0],j])==1, "Expected direct arm drive")
            cap = min(cfg.caps[ids[0]],cfg.p["effort"][j])
            m.actuator_forcerange[j] = [-cap,cap]
    d = mj.MjData(m)
    d.qpos[:] = initial
    d.ctrl[:] = initial[7:]
    mj.mj_forward(m,d)
    c = Controller(models)
    peak = np.zeros(31)
    first = None
    hard = np.zeros(31,int)
    bad_targets = clips = 0
    status = "no_velocity_entry"
    transitions = []
    for i in range(808):
        state = scene.feedback(d,i==0)
        if i==0:
            require(state.supine,"Model geometry failed")
        if state.upright and first is None:
            first = i
        try:
            cmd = c.step(i/50,state,Pad(),d.ctrl)
        except RuntimeError as exc:
            status = str(exc)
            break
        if not transitions or transitions[-1][1]!=c.mode:
            transitions.append([i,c.mode])
        if c.mode=="VELOCITY":
            status = "velocity_entry"
            break
        for _ in range(10):
            x = c.inner(cmd,d.qpos[7:],d.qvel[6:])
            bounded = np.clip(x,cfg.low,cfg.high)
            clips += int(np.any(x!=bounded))
            d.ctrl[:] = x if variation=="release" else bounded
            motor = cfg.kin.motors(d.ctrl)
            bad_targets += int(np.any((motor<cfg.hard_low)|(motor>cfg.hard_high)))
            mj.mj_step(m,d)
            peak = np.maximum(peak,np.abs(d.actuator_force))
            actual = cfg.kin.motors(d.qpos[7:])
            hard += (actual<cfg.hard_low)|(actual>cfg.hard_high)
        require(not any(w.number for w in d.warning),"Simulation instability")
    return dict(status=status,last_tick=i,first_upright_tick=first,events=transitions,
                pelvis_end_m=float(d.qpos[2]),inner_steps_requiring_clipping=clips,
                commanded_hard_limit_steps=bad_targets,
                simulated_feedback_hard_steps={n:int(v) for n,v in zip(cfg.motors,hard) if v},
                peak_arm_actuator_nm=dict(zip(cfg.joints[ARM],peak[ARM].tolist())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("release")
    ap.add_argument("capture",type=Path)
    args = ap.parse_args()
    cfg = Config(args.release)
    from motion_controller.simulation import Scene
    from motion_controller.core import Models
    require(mj.__version__=="3.17.0","Model version")
    scene = Scene(cfg.bundle)
    models = Models(cfg.bundle)
    info=json.loads((args.capture/"report.json").read_text())
    require(info["capture_passed"] and info["disabled_observed"]==31,"Incomplete capture")
    row = np.loadtxt(args.capture/"state.csv",delimiter=",",skiprows=1,max_rows=1)
    q = cfg.kin.joints(row[3:34])
    initial = reconstruct(scene,q,body_rotation(row[65:72])).qpos.copy()
    results = dict(scope="offline_simulation_only",floor="inferred flat plane",initial_velocity="zero",
                   other_actuators="unchanged release settings", measured_start={}, reference_start={},
                   cases=dict(release="Original release, no extra joint clip",
                              bounded="Joint clip only, release actuator settings",
                              arm_kp="Joint clip plus reduced arm P",
                              arm_pd="Joint clip plus reduced arm P and D",
                              arm_pd_caps="Joint clip plus reduced arm P and D and commissioning torque caps",
                              caps_only="Joint clip plus arm torque caps, release P and D",
                              groups="Joint clip plus reduced P for the named bilateral group only"))
    for label,pose in (("measured_start",initial),("reference_start",scene.starts[0])):
        for variation in ("release","bounded","arm_kp","arm_pd","arm_pd_caps","caps_only",*GROUPS):
            result = run(cfg,models,pose,variation)
            results[label][variation] = result
            print(label,variation,result["status"],result["events"],result["commanded_hard_limit_steps"],
                  round(result["pelvis_end_m"],3),flush=True)
            (args.capture/"rise_sim.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
