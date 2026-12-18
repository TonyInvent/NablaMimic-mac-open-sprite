"""Convert the pinned NablaMimic G1 corpus to OpenSprite v5 using MacMimic IK.

Run with OpenSprite-SuperMimic/.venv-umr/bin/python. Keep local outputs under data/.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
MAC = Path(os.getenv("MACMIMIC_ROOT", "~/mac_mimic")).expanduser()
UP = MAC / "data/OpenSprite-SuperMimic"
sys.path[:0] = [str(MAC/"src"), str(UP)]
from supermimic_mlx.robots import g1, opensprite
from retarget.processing import geometry_quality, refine_angles, robot_contract

DATA = ROOT/"data/lafan40"
SRC = Path(os.getenv("LAFAN1_G1_DIR", ROOT.parent/"xmimic-open-sprite/data/lafan1_g1"))
PARTS = DATA/"clips"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    manifest = {n: h for h, n in (s.split() for s in (ROOT/"scripts/lafan1_g1.sha256").read_text().splitlines()
                                 if s.strip() and not s.startswith("#"))}
    files = sorted(SRC.glob("*.csv"))
    if len(files) != 40 or {p.name: digest(p) for p in files} != manifest:
        raise ValueError("Expected the 40 G1 files pinned in scripts/lafan1_g1.sha256")
    return files


def resample(path):
    xyz, quat, angles, fps = g1.load_motion(path)
    n = len(xyz)
    t = np.arange(0., (n-1)/fps, 1./50) * fps
    i = np.minimum(t.astype(int), n-2)
    w = (t-i)[:,None]
    q = Slerp(np.arange(n), Rotation.from_quat(quat[:,[1,2,3,0]]))(t).as_quat()
    return np.c_[xyz[i]*(1-w)+xyz[i+1]*w, q[:,[3,0,1,2]], angles[i]*(1-w)+angles[i+1]*w], n


def floor_fit(m, poses, support):
    """Fit pelvis height to whole-body support after the joint speed projection."""
    d = mj.MjData(m)
    ids = np.flatnonzero((m.geom_contype != 0) | (m.geom_conaffinity != 0))
    box = m.geom_type[ids] == mj.mjtGeom.mjGEOM_BOX
    capsule = m.geom_type[ids] == mj.mjtGeom.mjGEOM_CAPSULE
    if not np.all(box | capsule | (m.geom_type[ids] == mj.mjtGeom.mjGEOM_SPHERE)):
        raise ValueError("Unexpected collision geometry")
    size = m.geom_size[ids]
    low = np.empty(len(poses))
    for i, pose in enumerate(poses):
        d.qpos[:] = pose
        mj.mj_kinematics(m, d)
        z = abs(d.geom_xmat[ids,6:])
        extent = size[:,0] + capsule * z[:,2] * size[:,1]
        extent[box] = (z[box]*size[box]).sum(1)
        low[i] = (d.geom_xpos[ids,2] - extent).min()
    # Preserve airborne phases. When lying or rolling, the feet need not support the body.
    dz = np.clip(support - low, -0.04, 0.04)
    lift = np.maximum(0.0005-low, gaussian_filter1d(dz, 1.5))
    poses[:,2] += lift
    return dict(max_lift_m=float(lift.max()), p95_abs_m=float(np.quantile(abs(lift),.95)),
                min_before_m=float(low.min()))


# Adapted from mac_mimic/tools/retarget_bones_g1.py for complete 30 Hz LAFAN1 recordings.
def body_positions(model, data, names):
    return np.stack([data.xpos[model.body(name).id] for name in names])


def retarget(path):
    output = PARTS
    poses, frames = resample(path)
    src = mj.MjModel.from_xml_path(g1.MJCF_PATH)
    dst, joints, limits, speeds = robot_contract()
    if [src.joint(i).name for i in range(1, src.njnt)] != list(g1.JOINT_NAMES):
        raise ValueError("G1 joint order differs from the LAFAN1 CSV")
    sd, dd = mj.MjData(src), mj.MjData(dst)
    mj.mj_forward(src, sd)
    mj.mj_forward(dst, dd)
    feet = [s+"_ankle_roll_link" for s in ("left","right")]
    knees = [s+"_knee_link" for s in ("left","right")]
    shoulders = [s+"_shoulder_roll_link" for s in ("left","right")]
    elbows = [s+"_elbow_link" for s in ("left","right")]
    # Each hand chain ends with different wrist axes on the two robots.
    hands_s = [s+"_wrist_yaw_link" for s in ("left","right")]
    hands_d = [s+"_wrist_roll_link" for s in ("left","right")]
    snames = feet+knees+shoulders+elbows+hands_s
    dnames = feet+knees+shoulders+elbows+hands_d
    s0 = body_positions(src, sd, snames) - sd.qpos[:3]
    d0 = body_positions(dst, dd, dnames) - dd.qpos[:3]
    sid = np.array([src.body(n).id for n in snames])
    did = np.array([dst.body(n).id for n in dnames])
    so = np.array([*sid[:2],src.body("torso_link").id])
    do = np.array([*did[:2],dst.body("waist_yaw_link").id])
    sr = sd.xmat[so].reshape(-1,3,3).copy()
    dr = dd.xmat[do].reshape(-1,3,3).copy()
    align = sr.transpose(0,2,1) @ dr
    # Scale stride by hip-to-ankle height. The pelvis origins differ between robots.
    hip = "left_hip_pitch_link"
    scale = (dd.xpos[dst.body(hip).id,2]-dd.xpos[did[0],2]) / (sd.xpos[src.body(hip).id,2]-sd.xpos[sid[0],2])
    sf = [np.flatnonzero((src.geom_bodyid == b) & (src.geom_contype != 0)) for b in sid[:2]]
    df = [dst.geom(s+"_foot_collision").id for s in ("left","right")]
    def source_ground():
        return np.array([(sd.geom_xpos[ids,2]-src.geom_size[ids,0]).min() for ids in sf])
    src_stand = -source_ground().mean()
    dst_stand = dd.qpos[2] - np.mean([dd.geom_xpos[b,2] - np.abs(dd.geom_xmat[b].reshape(3,3)[2]) @ dst.geom_size[b] for b in df])
    heights = []
    for pose in poses:
        sd.qpos[:] = pose
        mj.mj_kinematics(src, sd)
        heights.append(source_ground().min())
    offset = np.percentile(heights, 5)
    poses[:,2] -= offset
    support = np.maximum(0, np.asarray(heights)-offset) * scale
    arm_len = [np.linalg.norm(d0[6:8]-d0[4:6],axis=1),np.linalg.norm(d0[8:10]-d0[6:8],axis=1)]
    # Fit a small vertical pelvis offset along with the 31 hinges. This lets a
    # shorter reachable leg meet the same ground contact while preserving stride.
    columns = np.r_[2, np.arange(6, dst.nv)]
    axes = np.arange(len(columns))
    jac, jr = np.empty((3,dst.nv)), np.empty((3,dst.nv))
    posed_ids = [0,1,2,3,6,7,8,9]
    weights = [1.,1.,.35,.35,.45,.45,.6,.6]
    # Orientation residuals use radians, positional residuals meters.
    ang_weights = np.array([.08,.08,.06])
    history, foot_errors = [], []
    for frame, pose in enumerate(poses):
        sd.qpos[:] = pose
        mj.mj_kinematics(src, sd)
        root_R = sd.xmat[src.body("pelvis").id].reshape(3,3)
        dd.qpos[:2] = (pose[:2]-poses[0,:2])*scale
        root_z = scale*pose[2] + (dst_stand-scale*src_stand)*root_R[2,2]
        root_z = max(.055, root_z)
        if root_R[2,2] < .65 or pose[2] < .35:
            support[frame] = 0.
        dd.qpos[2] = root_z
        dd.qpos[3:7] = pose[3:7]
        if frame == 0:
            for side in ("left", "right"):
                knee = side + "_knee_joint"
                dd.qpos[dst.joint(knee).qposadr] = pose[src.joint(knee).qposadr]
                dd.qpos[dst.joint(side + "_elbow_joint").qposadr] = -.6
        sp = sd.xpos[sid]
        targets = dd.qpos[:3] + scale*(sp-pose[:3]) + (d0-scale*s0) @ root_R.T
        for child, parent, lengths in ((slice(6,8),slice(4,6),arm_len[0]),(slice(8,10),slice(6,8),arm_len[1])):
            vec = sp[child] - sp[parent]
            targets[child] = targets[parent] + vec * (lengths/np.linalg.norm(vec,axis=1))[:,None]
        rotations = sd.xmat[so].reshape(-1,3,3) @ align
        ground = np.maximum(0, source_ground()) * scale
        for k, geom in enumerate(df):
            R = rotations[k]
            # The box has its own local orientation and center relative to the ankle.
            box_R = Rotation.from_quat(dst.geom_quat[geom][[1,2,3,0]]).as_matrix()
            sole_z = R[2] @ dst.geom_pos[geom] - np.abs((R @ box_R)[2]) @ dst.geom_size[geom]
            targets[k,2] = ground[k] - sole_z
        prev = dd.qpos[7:].copy()
        for _ in range(32 if frame==0 else 5):
            mj.mj_kinematics(dst, dd)
            mj.mj_comPos(dst, dd)
            A, residual = [], []
            for idx, weight in zip(posed_ids,weights):
                mj.mj_jacBody(dst,dd,jac,None,did[idx])
                A.append(weight*jac[:,columns])
                residual.append(weight*(targets[idx]-dd.xpos[did[idx]]))
            current = dd.xmat[do].reshape(-1,3,3)
            delta = Rotation.from_matrix(rotations @ current.transpose(0,2,1)).as_rotvec()
            for body, angle, weight in zip(do,delta,ang_weights):
                mj.mj_jacBody(dst,dd,None,jr,body)
                A.append(weight*jr[:,columns])
                residual.append(weight*angle)
            # Penalize normal penetration using the relative contact Jacobian.
            mj.mj_collision(dst, dd)
            for contact in dd.contact:
                if contact.dist >= 0:
                    continue
                first, second = dst.geom_bodyid[contact.geom]
                mj.mj_jac(dst, dd, jac, None, contact.pos, first)
                mj.mj_jac(dst, dd, jr, None, contact.pos, second)
                A.append(2. * (contact.frame[:3] @ (jr-jac))[None,columns])
                residual.append(np.array([2. * (.001-contact.dist)]))
            A = np.concatenate(A)
            lhs = A.T @ A
            lhs[axes,axes] += .0004
            lhs[0,0] += .15
            rhs = A.T @ np.concatenate(residual)
            rhs[0] += .15*(root_z-dd.qpos[2])
            rhs[1:] += .00005*(prev-dd.qpos[7:]) - .00001*dd.qpos[7:]
            dq = np.linalg.solve(lhs,rhs)
            q = dd.qpos[7:]
            locked = ((q <= limits[:,0]+1e-6) & (dq[1:] < 0)) | ((q >= limits[:,1]-1e-6) & (dq[1:] > 0))
            if locked.any():
                free = np.r_[True, ~locked]
                dq[:] = 0
                dq[free] = np.linalg.solve(lhs[np.ix_(free,free)],rhs[free])
            dd.qpos[2] += np.clip(dq[0],-.015,.015)
            dd.qpos[7:] = np.clip(q + np.clip(dq[1:],-.16,.16), *limits.T)
        mj.mj_kinematics(dst,dd)
        foot_errors.append(np.linalg.norm(targets[:2]-dd.xpos[did[:2]], axis=1))
        history.append(dd.qpos.copy())
    qpos = np.stack(history)
    qpos[:,7:], refinement = refine_angles(qpos[:,7:],limits,speeds)
    correction = floor_fit(dst, qpos, support)
    quality = geometry_quality(dst,qpos)
    output.mkdir(exist_ok=True,parents=True)
    file = output / (path.stem+'.npz')
    tmp = file.with_suffix(".npz.tmp")
    with tmp.open("wb") as dest:
        np.savez_compressed(dest, qpos=qpos, fps=50., joint_names=joints,
                            source=str(path), asset_revision=opensprite.source.ASSET_REVISION)
    tmp.replace(file)
    report = {"source":str(path), "raw_frames":frames, "source_sha256":digest(path),
              "solver_sha256":digest(Path(__file__)), "file_sha256":digest(file), "output_frames":len(qpos),"leg_scale":float(scale),
              "ankle_target_error_p95_m_before_refine":float(np.quantile(foot_errors,.95)),
              "ground_correction":correction,"refinement":refinement,"quality":quality}
    tmp = file.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report,indent=2)+'\n')
    tmp.replace(file.with_suffix(".json"))
    return report


def convert(path):
    report = (PARTS/path.name).with_suffix(".json")
    if report.exists():
        row = json.loads(report.read_text())
        if (row["solver_sha256"] == digest(Path(__file__)) and row["source_sha256"] == digest(path)
                and row["file_sha256"] == digest(report.with_suffix(".npz"))):
            return row
    return retarget(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    files = sources()
    PARTS.mkdir(parents=True, exist_ok=True)
    print("40/40 verified", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(convert, files):
            print(Path(row["source"]).stem, row["output_frames"], row["ground_correction"],
                  row["quality"]["self_fraction_below_minus_1cm"], flush=True)
