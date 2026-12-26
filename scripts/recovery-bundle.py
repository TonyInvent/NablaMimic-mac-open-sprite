"""Build an isolated simulation-only checkpoint and test against the six v2 batches."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import sys

import mujoco as mj
import numpy as np
import onnx

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/recovery"
BASE = ROOT / "runs/v2/unpacked"
RISE_ONLY = "--rise-only" in sys.argv
WRIST_PATCH = "--wrist-patch" in sys.argv
SUFFIX = "-wrists" if WRIST_PATCH else ("-rise" if RISE_ONLY else "")
OUT = RUN / ("offline" + SUFFIX)
B = OUT / "bundle"
SEEDS = (17732, 39126, 91247, 81276, 27182, 31415)
WR = [18, 19, 20, 25, 26, 27]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def interface(path):
    g = onnx.load(path).graph
    return [(v.name, v.type.SerializeToString()) for v in [*g.input, *g.output]]


def build(tag):
    src = BASE / "bundle"
    meta = json.loads((src / "manifest.json").read_text())
    assert json.loads((RUN / "training.json").read_text())["base"] == sha(
        src / "rise.onnx"
    )
    walk = RUN / "walk/actor"
    dance = RUN / "dance/actor"
    w = json.loads((walk / "contract.json").read_text())
    f = json.loads((dance / "contract.json").read_text())
    digest = w["control_profile_sha256"]
    assert (
        digest == f["control_profile_sha256"]
        and digest != meta["control_profile_sha256"]
    )
    assert w["iteration"] == f["iteration"] == 1000 and f["frames"] == 960
    assert w["policy_onnx_sha256"] == sha(walk / "policy.onnx")
    assert f["onnx_sha256"] == sha(dance / "pocket_funk_floor.onnx")
    paths = [
        RUN / "models" / (tag + ".onnx"),
        walk / "policy.onnx",
        dance / "pocket_funk_floor.onnx",
    ]
    if RISE_ONLY:
        paths[1:] = [src / "velocity.onnx", src / "dance.onnx"]
    for name, model in zip(meta["actors"], paths, strict=True):
        assert interface(src / name) == interface(model)
        onnx.checker.check_model(str(model), full_check=True)
    with np.load(src / "profile.npz") as z:
        p = dict(z)
    p["kp"][WR] = 8.0
    p["kd"][WR] = 0.35
    assert list(p["joints"]) == w["joint_names"] == f["joint_names"]
    for key, a, b in [
        ("kp", "stiffness", "simulation_kp"),
        ("kd", "damping", "simulation_kd"),
    ]:
        np.testing.assert_allclose(p[key], w[a])
        np.testing.assert_allclose(p[key], f[b])
    m = mj.MjModel.from_binary_path(str(src / "scene.mjb"))
    m.actuator_gainprm[WR, 0] = 8
    m.actuator_biasprm[WR, 1:3] = [-8, -0.35]
    np.testing.assert_allclose(m.actuator_gainprm[:, 0], p["kp"])
    np.testing.assert_allclose(m.actuator_forcerange, f["simulation_force_range"])
    np.testing.assert_allclose(m.actuator_forcerange[:, 1], w["effort_limit"])
    np.testing.assert_allclose(m.jnt_range[1:], p["ranges"])
    if RISE_ONLY:
        digest = meta["control_profile_sha256"]
        with np.load(src / "profile.npz") as z:
            p = dict(z)
        m = mj.MjModel.from_binary_path(str(src / "scene.mjb"))
    B.mkdir(parents=True)
    np.savez(B / "profile.npz", **p)
    mj.mj_saveModel(m, str(B / "scene.mjb"))
    if RISE_ONLY:
        for filename in ("scene.mjb", "profile.npz"):
            shutil.copy(src / filename, B)
    shutil.copy(src / "starts.npy", B)
    for name, model in zip(meta["actors"], paths, strict=True):
        shutil.copy(model, B / name)
    meta["actors"] = {k: sha(B / k) for k in meta["actors"]}
    meta["hashes"] = {k: sha(B / k) for k in meta["hashes"]}
    meta["control_profile_sha256"] = digest
    meta["training"] = dict(
        base=meta.pop("rise_source"),
        method="recovery decoder head",
        candidate=tag,
        hardware_qualified=False,
    )
    (B / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    dest = OUT / "motion_controller"
    dest.mkdir()
    for file in (BASE / "motion_controller").glob("*.py"):
        if file.name != "candidate_pins.py":
            shutil.copy(file, dest)
    (dest / "candidate_pins.py").write_text(
        f"ACTORS = {meta['actors']!r}\nPROFILE = {digest!r}\n"
    )
    for name in ["opensprite-motion.sh", "THIRD_PARTY_NOTICES.md", "NOTICE", "LICENSE"]:
        shutil.copy(BASE / name, OUT)
    print(json.dumps(meta, indent=2))


def init():
    global scene, models, poses, verify
    sys.path.insert(0, str(OUT))
    from motion_controller import verify

    scene = verify.Scene(B)
    models = verify.Models(B)
    poses = {
        seed: np.load(ROOT / f"runs/v2/v2-selected/{seed}/bundle/starts.npy")
        for seed in SEEDS
    }
    verify.scene, verify.models = scene, models


def trial(item):
    seed, i = item
    scene.starts = poses[seed]
    return dict(seed=seed, **verify.trial(i))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rise-only", action="store_true")
    mode.add_argument("--wrist-patch", action="store_true")
    parser.add_argument("--tag")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.tag and WRIST_PATCH:
        parser.error("Build the wrist patch with recovery-wrists.py first")
    if args.tag:
        build(args.tag)
    if args.verify:
        jobs = [(seed, i) for seed in SEEDS for i in range(120)]
        with (
            (RUN / f"regression{SUFFIX}.jsonl").open(
                "x"
            ) as fp,
            ProcessPoolExecutor(args.workers, initializer=init) as pool,
        ):
            for n, r in enumerate(pool.map(trial, jobs), 1):
                print(json.dumps(r), file=fp, flush=True)
                if n % 30 == 0:
                    print(n, "/720", flush=True)
