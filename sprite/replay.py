"""Run closed-loop ONNX inference on the native MuJoCo scene."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

from .assets import robot, scene


def replay(path):
    spec = json.loads((path/"contract.json").read_text())
    model = path/"actor.onnx"
    if hashlib.sha256(model.read_bytes()).hexdigest() != spec["onnx"]["sha256"]:
        raise ValueError("ONNX checksum mismatch")
    if hashlib.sha256((path/"reference.npz").read_bytes()).hexdigest() != spec["onnx"]["reference_sha256"]:
        raise ValueError("Reference checksum mismatch")
    if (spec["robot"]["asset_revision"] != robot.source.ASSET_REVISION or
            spec["robot"]["control_profile_sha256"] != robot.source.CONTROL_PROFILE_SHA256):
        raise ValueError("OpenSprite v5 asset or control profile changed")
    if spec["robot"]["joint_names"] != list(robot.JOINT_NAMES):
        raise ValueError("OpenSprite joint order mismatch")
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    session = ort.InferenceSession(str(model), opt, providers=["CPUExecutionProvider"])
    m = scene.build_model(visual=False)
    pelvis = m.body("robot/pelvis_link").id
    waist = m.body("robot/"+robot.COM_BODY).id
    refs = np.load(path/"reference.npz")
    q, v = refs["qpos"], refs["qvel"]
    rows, traces = [], {}
    for name, clip in spec["clips"].items():
        start, steps = clip["start"], clip["steps"]
        d = mujoco.MjData(m)
        d.qpos[:], d.qvel[:] = q[start], v[start]
        a = np.zeros(31, 'f')
        history = np.zeros((1,10,99), 'f')
        poses = [d.qpos.copy()]
        for i in range(start, start+steps):
            mujoco.mj_kinematics(m, d)
            obs = np.r_[d.qpos[7:]-robot.default_joint_pos(), .2*d.qvel[6:], .5*d.qvel[3:6], -d.xmat[pelvis,6:], a]
            if i == start:
                history[:] = obs
            else:
                history[:, :-1] = history[:, 1:]
                history[:, -1] = obs
            inputs = dict(history=history, waist=d.xmat[waist].reshape(1,3,3).astype("f"), frame=np.array([i]))
            action, ctrl = session.run(None, inputs)
            a = action[0]
            d.ctrl[:] = ctrl[0]
            mujoco.mj_step(m, d, nstep=robot.DECIMATION)
            poses.append(d.qpos.copy())
            ref = q[i+1]
            tilt = 2 * abs(np.sum(d.qpos[4:6]**2)-np.sum(ref[4:6]**2))
            failed = abs(d.qpos[2]-ref[2]) > .25 or tilt > .8
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                raise FloatingPointError(name)
            if failed:
                break
        traces[name] = np.array(poses)
        err = traces[name][1:] - q[start+1:start+len(poses)]
        rows.append(dict(clip=name, completed=not bool(failed), steps=len(err), total=steps,
                         joint_mae_deg=float(np.rad2deg(abs(err[:,7:]).mean())),
                         pelvis_final_error_m=float(np.linalg.norm(err[-1,:3])),
                         pelvis_max_error_m=float(np.linalg.norm(err[:,:3],axis=1).max())))
        print(rows[-1])
    np.savez_compressed(path/"replay.npz", **traces)
    (path/"replay.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    replay(ap.parse_args().directory)
