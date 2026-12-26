"""Build the v2.1.1 offline profile using the checksum-verified v2.1 release."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sprite import v2
from sprite.recovery_profile import WRIST


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(src):
    out = ROOT / "runs/recovery/offline-wrists"
    source = src / "bundle"
    meta = json.loads((source / "manifest.json").read_text())
    prev = json.loads((ROOT / "results/controller-v2.1/validation.json").read_text())
    if meta["actors"] != prev["sha256"] or meta["control_profile_sha256"] != v2.DIGEST:
        raise ValueError("Expected the original v2.1 release")
    for name, digest in {**meta["actors"], **meta["hashes"]}.items():
        if sha(source / name) != digest:
            raise ValueError(name)

    with np.load(source / "profile.npz") as data:
        p = dict(data)
    m = mj.MjModel.from_binary_path(str(source / "scene.mjb"))
    overrides = v2.OVERRIDES.copy()
    wrists = {f"{side}_wrist_{axis}_joint" for side in ("left", "right")
              for axis in ("yaw", "pitch", "roll")}
    kp, kd, cap = WRIST
    for name in sorted(wrists):
        i = list(p["joints"]).index(name)
        if m.joint(i + 1).name != "robot/" + name or m.actuator_trnid[i, 0] != i + 1:
            raise ValueError(name)
        np.testing.assert_allclose([p["kp"][i], p["kd"][i]], [10, 0.5])
        np.testing.assert_allclose(m.actuator_forcerange[i], [-cap, cap])
        np.testing.assert_allclose(m.jnt_actfrcrange[i + 1], [-cap, cap])
        if not (m.actuator_forcelimited[i] and m.jnt_actfrclimited[i+1]):
            raise ValueError(name)
        overrides[name] = WRIST
        p["kp"][i] = m.actuator_gainprm[i, 0] = kp
        p["kd"][i] = kd
        m.actuator_biasprm[i, 1:3] = [-kp, -kd]
    np.testing.assert_allclose(m.actuator_gainprm[:, 0], p["kp"])
    np.testing.assert_allclose(m.actuator_biasprm[:, 1], -p["kp"])
    np.testing.assert_allclose(m.actuator_biasprm[:, 2], -p["kd"])
    profile = dict(v2.PROFILE, kp_kd_effort=overrides)
    digest = hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()
    meta["control_profile_sha256"] = digest
    meta["release"] = "v2.1.1"
    meta["wrist_profile"] = dict(kp=kp, kd=kd, effort_nm=cap, joints=sorted(wrists))
    b = out / "bundle"
    b.mkdir(parents=True)
    for file in [*meta["actors"], "starts.npy"]:
        shutil.copy(source / file, b)
    np.savez(b / "profile.npz", **p)
    mj.mj_saveModel(m, str(b / "scene.mjb"))
    meta["hashes"] = {name: sha(b / name) for name in meta["hashes"]}
    (b / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    dest = out / "motion_controller"
    dest.mkdir()
    for file in (src / "motion_controller").glob("*.py"):
        if file.name != "candidate_pins.py":
            shutil.copy(file, dest)
    (dest / "candidate_pins.py").write_text(
        f"ACTORS = {meta['actors']!r}\nPROFILE = {digest!r}\n"
    )
    for name in ["opensprite-motion.sh", "THIRD_PARTY_NOTICES.md", "NOTICE", "LICENSE"]:
        shutil.copy(src / name, out)
    print(out, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    build(parser.parse_args().source)
