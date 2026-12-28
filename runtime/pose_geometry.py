"""Offline geometric assessment only. An inferred plane cannot confirm floor support."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from bridge import Config, require
from imu import body_rotation, waist_rotation


def reconstruct(scene, q, R):
    """Align the lowest collision primitive to a flat plane for a model-only estimate."""
    m = scene.m
    d = mj.MjData(m)
    d.qpos[:3] = 0
    mj.mju_mat2Quat(d.qpos[3:7],np.ascontiguousarray(R).ravel())
    d.qpos[7:] = q
    mj.mj_forward(m,d)
    heights = []
    for i in range(m.ngeom):
        if i==scene.floor:
            continue
        z = d.geom_xmat[i,6:]
        size = m.geom_size[i]
        if m.geom_type[i]==mj.mjtGeom.mjGEOM_BOX:
            extent = abs(z) @ size
        elif m.geom_type[i]==mj.mjtGeom.mjGEOM_CAPSULE:
            extent = size[0]+abs(z[2])*size[1]
        else:
            raise ValueError("Unsupported collision shape")
        heights.append(d.geom_xpos[i,2]-extent)
    d.qpos[2] = -min(heights)-1e-7
    mj.mj_forward(m,d)
    return d


def geometry(scene, d):
    state = scene.feedback(d,True)
    m = scene.m
    gaps = {}
    for side,sign in (("left",1),("right",-1)):
        for name,limit in (("wrist_roll",.16),("elbow",.16),("ankle_roll",.075)):
            x = d.body(f"robot/{side}_{name}_link").xpos-d.xpos[scene.waist]
            gap = float(sign*(state.waist.T@x)[1])
            gaps[side+"_"+name] = dict(m=gap,required_m=limit,passed=gap>=limit)
    collisions = [dict(pair=[m.geom(int(g)).name for g in c.geom],depth_m=float(-c.dist))
                  for c in d.contact if scene.floor not in c.geom and c.dist<0]
    return dict(geometry_pass=bool(state.supine),lateral_clearance=gaps,self_contacts=collisions,
                hip_heel_m=state.hip_heel,hip_elbow_m=state.hip_elbow,
                waist_matrix_error=float(abs(waist_rotation(state.root,d.qpos[7:])-state.waist).max()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("release")
    ap.add_argument("--capture", type=Path)
    ap.add_argument("--out", type=Path,required=True)
    args = ap.parse_args()
    cfg = Config(args.release)
    from motion_controller.simulation import Scene
    require(mj.__version__=="3.17.0","Unexpected MuJoCo version")
    scene = Scene(cfg.bundle)
    require([scene.m.joint(i).name for i in range(1,32)]==["robot/"+j for j in cfg.joints],"Joint order")
    if args.capture:
        feedback = np.loadtxt(args.capture/"state.csv",delimiter=",",skiprows=1,ndmin=2)
        require(feedback.shape[1]==75 and np.isfinite(feedback).all(),"Bad telemetry")
        q = cfg.kin.joints(feedback[:,3:34])
        poses = [geometry(scene,reconstruct(scene,j,body_rotation(s[65:72]))) for j,s in zip(q,feedback)]
        source = "captured_pose_model_estimate"
    else:
        poses = []
        for row in scene.starts:
            R = np.empty(9)
            mj.mju_quat2Mat(R,row[3:7])
            poses.append(geometry(scene,reconstruct(scene,row[7:],R.reshape(3,3))))
        source = "reference_starts"
    result = dict(source=source,measured_floor_contact=False,controller_admission=False,
                  samples=len(poses),passed=sum(p["geometry_pass"] for p in poses),
                  worst_waist_error=max(p["waist_matrix_error"] for p in poses),
                  collision_frames=sum(bool(p["self_contacts"]) for p in poses),
                  failed_gaps={k:sum(not p["lateral_clearance"][k]["passed"] for p in poses)
                               for k in poses[0]["lateral_clearance"]},initial=poses[0])
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    if args.capture:
        np.savetxt(args.out.with_name("model_gaps.csv"),
                   [(p["hip_heel_m"],p["hip_elbow_m"]) for p in poses],
                   delimiter=",",header="model_hip_heel_m,model_hip_elbow_m")
    print(result)


if __name__=="__main__":
    main()
