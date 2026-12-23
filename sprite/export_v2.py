"""Export OMC v2 walk and dance checkpoints using the original offline exporters."""

import argparse
import json
from pathlib import Path
import shutil
import sys

from .v2 import activate, BASE, DIGEST, XM

RUN = Path("runs/v2")


def walk(robot):
    from xsoma.opensprite import export as ex

    relative = Path("policies/opensprite-velocity-100k/contract.json")
    template = json.loads((ex.ROOT / relative).read_text())
    if template["control_profile_sha256"] != BASE or tuple(template["joint_names"]) != robot.JOINT_NAMES:
        raise ValueError("Unexpected walking policy template")
    template.update(
        control_profile_sha256=DIGEST,
        hardware_qualified=False,
        stiffness=[robot.kp(n) for n in robot.JOINT_NAMES],
        damping=[robot.kd(n) for n in robot.JOINT_NAMES],
        effort_limit=[robot.motor_of(n)[0] for n in robot.JOINT_NAMES],
    )
    ex.ROOT = RUN / "walk/template"
    (ex.ROOT / relative).parent.mkdir(parents=True, exist_ok=True)
    (ex.ROOT / relative).write_text(json.dumps(template, indent=2))
    ex.export(RUN / "walk/ckpt/001000.npz", RUN / "walk/actor")


def dance():
    sys.path.insert(0, str(XM))
    from xmimic.mac import export_floor as ex, groove_eval as ev

    ex.OUT = ev.OUT = RUN / "dance/eval"
    ex.OUT.mkdir(parents=True, exist_ok=True)
    ex.REFERENCE = ex.OUT / "reference.npz"
    shutil.copyfile(XM / "results/opensprite/pocket-funk/reference.npz", ex.REFERENCE)
    ex.DEST = RUN / "dance/actor"
    ex.DEST.mkdir(exist_ok=True)
    shutil.copyfile(XM / "policies/pocket-funk-floor/replay.py", ex.DEST / "replay.py")
    sys.argv[1:] = [str(RUN / "dance/ckpt_001000.npz")]
    ev.main()
    ex.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=["dance", "walk"])
    args = parser.parse_args()
    robot = activate()
    if args.policy == "dance":
        dance()
    else:
        walk(robot)
