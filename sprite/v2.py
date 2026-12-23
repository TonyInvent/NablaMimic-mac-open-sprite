"""Run a training or evaluation module with the isolated OMC v2 simulation profile."""

import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
from dataclasses import replace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
XS = Path(os.getenv("XSOMA_ROOT", ROOT.parent / "xsoma-open-sprite"))
XM = Path(os.getenv("XMIMIC_ROOT", ROOT.parent / "xmimic-open-sprite"))
BASE = "184ec989fd24b4bc6ea5034e6fdae796b5b9ce83ef2c884dfe4fc61d8d6987dc"
OVERRIDES = {
    f"{side}_{joint}_joint": (10.0, 0.5, 3.0) if joint.startswith("wrist") else (30.0, 1.2, 12.5)
    for side in ("left", "right")
    for joint in ("shoulder_yaw", "elbow", "wrist_yaw", "wrist_pitch", "wrist_roll")
}
PROFILE = dict(base_sha256=BASE, kp_kd_effort=OVERRIDES, caps="actuator_and_joint")
DIGEST = hashlib.sha256(json.dumps(PROFILE, sort_keys=True).encode()).hexdigest()


def activate():
    sys.path[:0] = [str(XS), str(XM)]
    from xsoma.opensprite.assets import robot, scene

    source = robot.source
    if source.CONTROL_PROFILE_SHA256 != BASE:
        raise ValueError("Unexpected base control profile")
    controls = dict(source.JOINT_CONTROL)
    for name, (kp, kd, limit) in OVERRIDES.items():
        controls[name] = replace(controls[name], kp=kp, kd=kd, command_effort_nm=limit)
    source.JOINT_CONTROL = controls
    source.CONTROL_PROFILE_SHA256 = DIGEST
    # MJCF also caps the summed actuator torque at the joint, independently
    # of actuator.forcerange. Change the in-memory simulation spec only.
    original = robot.robot_spec

    def robot_spec():
        spec = original()
        for name, (_, _, limit) in OVERRIDES.items():
            joint = spec.joint(name)
            joint.actfrcrange[:] = [-limit, limit]
        return spec

    robot.robot_spec = robot_spec
    m = scene.build_model(visual=False)
    check(m, robot)
    print("OMC v2 simulation profile", DIGEST, flush=True)
    return robot


def check(m, robot):
    import mujoco as mj

    d = mj.MjData(m)
    for name, (kp, kd, limit) in OVERRIDES.items():
        i = robot.JOINT_NAMES.index(name)
        assert m.joint(i + 1).name == "robot/" + name
        np.testing.assert_allclose(
            [m.actuator_gainprm[i, 0], *m.actuator_biasprm[i, 1:3], *m.actuator_forcerange[i]],
            [kp, -kp, -kd, -limit, limit],
        )
        np.testing.assert_array_equal(m.jnt_range[i + 1], robot.MODEL.joint(name).range)
        np.testing.assert_allclose(m.jnt_actfrcrange[i + 1], [-limit, limit])
        if not (m.jnt_actfrclimited[i + 1] and m.actuator_forcelimited[i]):
            raise ValueError(name)
        for sign in (-1, 1):
            d.ctrl[i] = sign * 1.01 * limit / kp
            mj.mj_forward(m, d)
            np.testing.assert_allclose([d.actuator_force[i], d.qfrc_actuator[i + 6]], sign * limit)
        d.ctrl[i] = 0


if __name__ == "__main__":
    robot = activate()
    module = sys.argv.pop(1)
    if module == "check":
        from xsoma.opensprite import engine

        check(engine.model(), robot)
        print(json.dumps(PROFILE, indent=2))
    else:
        runpy.run_module(module, run_name="__main__", alter_sys=True)
