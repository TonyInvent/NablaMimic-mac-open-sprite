"""Screen v2 EMA checkpoints in simulation before full export and sequence testing."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
import mujoco as mj

from motion_controller.core import Controller, Pad
from motion_controller.simulation import Scene
from motion_controller.wrist_audit import AXES, LIMIT
from .v2 import ROOT, DIGEST

TREE = ROOT / "runs/v2"
BASE = TREE / "candidate-000400/bundle"
START = 103368
COUNT = 350


def cache():
    from .v2 import activate

    activate()
    from .task import SpriteTask
    from nablapo.config import resolve

    cfg = resolve(TREE / "lafan40/config.resolved.toml").config
    env = SpriteTask(cfg.task).make_env(eval_mode=True)
    # Match the full export's matrix sizes to keep the encoded slice reproducible.
    first = START // 4096 * 4096
    idx = np.arange(first, first + 4096)
    goal = np.asarray(env.goal_feat)[
        np.minimum(idx[:, None] + np.arange(10), np.asarray(env.ref_last)[idx, None])
    ]
    np.save(TREE / "goals.npy", goal.reshape(len(idx), -1))
    model = onnx.load(BASE / "rise.onnx")
    for t in model.graph.initializer:
        if t.name in ("orientations", "embeddings", "setpoints"):
            t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(t)[START : START + COUNT], t.name))
    onnx.save(model, TREE / "template.onnx")


def decoder(update):
    from nablapo.policy.load import _mlp, _silu

    params = {}
    enc = []
    with np.load(TREE / f"lafan40/ckpt/actor_{update:06d}.npz") as data:
        for i in range(5):
            layer = []
            for j, key in enumerate(["w", "b", "g", "beta"] if i < 4 else ["w", "b"]):
                layer.append(data[f"actor/['enc'][{i}][{j}]"])
                params[key + str(i)] = data[f"actor/['dec'][{i}][{j}]"]
            enc.append(layer)
    features = np.load(TREE / "goals.npy")
    first = START % 4096
    params["embeddings"] = np.tanh(_mlp(enc, features, _silu, "ln1p"))[first : first + COUNT]
    model = onnx.load(TREE / "template.onnx")
    for t in model.graph.initializer:
        if t.name in params:
            t.CopyFrom(numpy_helper.from_array(np.asarray(params.pop(t.name), "f"), t.name))
    if params:
        raise ValueError(list(params))
    if update == 400:
        base = onnx.load(TREE / "template.onnx")
        for a, b in zip(base.graph.initializer, model.graph.initializer, strict=True):
            np.testing.assert_allclose(numpy_helper.to_array(a), numpy_helper.to_array(b), atol=1e-6)
    return model.SerializeToString()


def init():
    global scene, models, options, current, original
    if json.loads((BASE / "manifest.json").read_text())["control_profile_sha256"] != DIGEST:
        raise ValueError("Expected v2 plant")
    scene = Scene(BASE)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    with np.load(BASE / "profile.npz") as d:
        p = dict(d)
    original = p["delta"].copy()
    p["entry"] = 0
    models = SimpleNamespace(p=p, walk=ort.InferenceSession(str(BASE / "velocity.onnx"), options))
    current = None


def trial(item):
    global current
    update, idx, arm, scale, *extra = item
    if current != update:
        models.rise = ort.InferenceSession(str(TREE / f"screen/{update}.onnx"), options)
        current = update
    p = models.p
    p["delta"][:] = original
    p["delta"][:, 14:] = arm * original[:, 14:]
    if extra:
        from .rise_adjust import adjust

        adjust(p["delta"], extra[0])
    p["gains"][4] = scale
    c = Controller(models)
    m = scene.m
    delay, friction = [(0, 1.0), (2, 0.9), (4, 1.12)][idx % 3]
    m.geom_friction[scene.floor, 0] = friction
    d = mj.MjData(m)
    d.qpos[:] = scene.starts[idx]
    d.ctrl[:] = d.qpos[7:]
    mj.mj_forward(m, d)
    prev = d.ctrl.copy()
    hi, lo = m.jnt_range[1 + AXES, 1], m.jnt_range[1 + AXES, 0]
    speed = depth = excess = tau = 0.0
    failed = None
    try:
        for i in range(700):
            s = scene.feedback(d, i == 0)
            cmd = c.step(i / 50, s, Pad(), d.ctrl)
            if c.mode == "VELOCITY":
                break
            for j in range(10):
                d.ctrl[:] = c.inner(prev if j < delay else cmd, d.qpos[7:], d.qvel[6:])
                mj.mj_step(m, d)
                speed = max(speed, float(np.max(abs(d.qvel[6:]) / p["speed"])))
                q = d.qpos[7 + AXES]
                excess = max(excess, float(np.maximum(q - hi, lo - q).max()))
                ids = np.where(d.efc_type == LIMIT)[0]
                for k in ids:
                    if d.efc_id[k] - 1 in AXES:
                        tau = max(tau, float(abs(d.efc_force[k])))
                for contact in d.contact:
                    if scene.floor not in contact.geom:
                        depth = max(depth, float(-1000 * contact.dist))
            prev = cmd
            if any(w.number for w in d.warning):
                raise RuntimeError("physics warning")
        if c.mode != "VELOCITY":
            raise RuntimeError("late")
    except RuntimeError as e:
        failed = str(e)
    return dict(
        update=update,
        index=idx,
        arm=arm,
        scale=scale,
        failed=failed,
        depth=depth,
        speed=speed,
        excess=float(np.rad2deg(excess)),
        tau=tau,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start", type=int)
    ap.add_argument("end", type=int)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--count", type=int, default=3)
    ap.add_argument("--cache", action="store_true")
    a = ap.parse_args()
    out = TREE / "screen"
    out.mkdir(exist_ok=True)
    if a.cache:
        cache()
    with ProcessPoolExecutor(a.workers, initializer=init) as pool:
        for update in range(a.start, a.end + 1, 10):
            dest = out / f"{update}.onnx"
            if not dest.exists():
                dest.write_bytes(decoder(update))
            todo = [
                (update, i, arm, scale)
                for arm, scale in [(1, 0.78009), (0, 1.0), (0.5, 0.6), (0, 0.3)]
                for i in range(a.count)
            ]
            rows = list(pool.map(trial, todo))
            (out / f"{update}-{a.count}.json").write_text(json.dumps(rows, indent=2))
            print(
                update,
                sum(r["failed"] is None and r["depth"] == 0 and r["speed"] <= 1 for r in rows),
                flush=True,
            )


if __name__ == "__main__":
    main()
