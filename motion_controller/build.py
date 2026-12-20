"""Build a relocatable three-policy bundle from the three project checkouts."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import mujoco as mj
import numpy as np
from sprite.rise import Simulator, TUNED, offsets, sample_starts, ENTRY, heading, robot
from .core import DIGESTS


def build(out, rise, walk, dance):
    sim = Simulator(rise)
    x = json.loads((walk / "contract.json").read_text())
    f = json.loads((dance / "contract.json").read_text())
    for meta in [x, f]:
        for key, ref in dict(
            asset_revision=robot.source.ASSET_REVISION,
            control_profile_sha256=robot.source.CONTROL_PROFILE_SHA256,
            joint_names=list(robot.JOINT_NAMES),
            policy_dt=0.02,
            decimation=10,
            iteration=1000,
        ).items():
            if meta[key] != ref:
                raise ValueError(key)
        for key, ref in dict(default_joint_pos=sim.q0, action_scale=np.full(31, 0.25)).items():
            np.testing.assert_allclose(meta[key], ref)
    for meta, checks in [
        (
            x,
            dict(
                action_offset=sim.q0,
                stiffness=sim.kp,
                damping=sim.kd,
                velocity_limit=sim.speed,
                effort_limit=sim.effort,
            ),
        ),
        (
            f,
            dict(
                simulation_kp=sim.kp,
                simulation_kd=sim.kd,
                simulation_force_range=sim.m.actuator_forcerange,
            ),
        ),
    ]:
        for k, v in checks.items():
            np.testing.assert_allclose(meta[k], v)
    if (
        not x["arm_swing"]
        or x["algorithm"] != "XSoma"
        or f["frames"] != 960
        or f["clip"] != "pocket_funk"
    ):
        raise ValueError("Unexpected policy")
    files = [rise / "actor.onnx", walk / "policy.onnx", dance / "pocket_funk_floor.onnx"]
    for file, digest in zip(files, DIGESTS.values()):
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(file)
    out.mkdir(parents=True, exist_ok=False)
    for file, name in zip(files, DIGESTS):
        shutil.copyfile(file, out / name)
    p = TUNED
    np.savez(
        out / "profile.npz",
        q0=sim.q0,
        kp=sim.kp,
        kd=sim.kd,
        speed=sim.speed,
        effort=sim.effort,
        ranges=sim.m.jnt_range[1:],
        delta=offsets(p),
        ref=heading(sim.refs[ENTRY]),
        entry=ENTRY,
        gains=[
            p.waist_gain,
            p.waist_damping,
            p.wrist_gain,
            p.wrist_damping,
            p.wrist_target,
            p.wrist_margin,
            p.brake,
        ],
        joints=robot.JOINT_NAMES,
    )
    mj.mj_saveModel(sim.m, str(out / "scene.mjb"))
    poses, skipped = sample_starts(sim, 39126, 120)
    np.save(out / "starts.npy", poses)
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                actors=DIGESTS,
                mujoco=mj.__version__,
                seed=39126,
                rejected=skipped,
                hashes={
                    f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                    for f in out.iterdir()
                    if f.suffix != ".onnx"
                },
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--rise", type=Path, default=Path("runs/lafan40/eval_001500/onnx"))
    parser.add_argument(
        "--walk", type=Path, default=Path("../xsoma-open-sprite/results/opensprite/arm-swing/actor")
    )
    parser.add_argument(
        "--dance", type=Path, default=Path("../xmimic-open-sprite/policies/pocket-funk-floor")
    )
    build(**vars(parser.parse_args()))
