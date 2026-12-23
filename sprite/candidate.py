"""Build an offline-only v2 evaluation tree with its own pinned ONNX identities."""

from dataclasses import replace
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np

from .v2 import activate, DIGEST, ROOT


def candidate(update, output, tuned=False, seed=39126):
    from .rise_adjust import UPDATE_1000

    if tuned and update != 1000:
        raise ValueError("This adjustment is specific to update 1000")
    robot = activate()
    from motion_controller.build import TUNED, build

    tree = ROOT / "runs/v2"
    rise = tree / f"lafan40/eval_{update:06d}/onnx"
    walk = tree / "walk/actor"
    dance = tree / "dance/actor"
    contracts = [json.loads((p / "contract.json").read_text()) for p in (rise, walk, dance)]
    r, w, f = contracts
    for key, expected in [
        ("kp", [robot.kp(n) for n in robot.JOINT_NAMES]),
        ("kd", [robot.kd(n) for n in robot.JOINT_NAMES]),
        ("effort_limit", [robot.motor_of(n)[0] for n in robot.JOINT_NAMES]),
    ]:
        np.testing.assert_allclose(r["robot"][key], expected)
    actors = {
        "rise.onnx": r["onnx"]["sha256"],
        "velocity.onnx": w["policy_onnx_sha256"],
        "dance.onnx": f["onnx_sha256"],
    }
    for path, contract in [(tree / "walk/ckpt/001000.npz", w), (tree / "dance/ckpt_001000.npz", f)]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != contract["checkpoint_sha256"]:
            raise ValueError("Mismatched checkpoint")
    # Keep the original angular margins. Disable the v1 wrist gain attenuation.
    profile = replace(TUNED, wrist_gain=1.0, wrist_damping=1.0)
    output.mkdir(parents=True, exist_ok=False)
    build(
        output / "bundle",
        rise,
        walk,
        dance,
        digests=actors,
        update=update,
        profile=profile,
        seed=seed,
        adjustment=UPDATE_1000 if tuned else None,
    )
    code = output / "motion_controller"
    code.mkdir()
    for name in (
        "__init__",
        "core",
        "scenario",
        "simulation",
        "cli",
        "verify",
        "xbox",
        "wrist_audit",
        "wrist_trace",
    ):
        shutil.copyfile(ROOT / "motion_controller" / f"{name}.py", code / f"{name}.py")
    (code / "candidate_pins.py").write_text(f"ACTORS = {actors!r}\nPROFILE = {DIGEST!r}\n")
    shutil.copy(ROOT / "opensprite-motion.sh", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("update", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=39126)
    parser.add_argument("--tuned", action="store_true")
    candidate(**vars(parser.parse_args()))
