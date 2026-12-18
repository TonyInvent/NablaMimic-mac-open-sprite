"""Bake goal embeddings and next-pose targets into a batch-one ONNX decoder."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper
import onnxruntime as ort
from scipy.spatial.transform import Rotation
from nablapo.policy.load import load, _mlp, _silu
from nablapo.config import resolve

from .task import SpriteTask
from .assets import BANKS, robot


def export(path, out):
    run = path.parent
    cfg = resolve(run/"config.resolved.toml").config
    env = SpriteTask(cfg.task).make_env(eval_mode=True)
    pi = load(path)
    digest = hashlib.sha256(BANKS[cfg.task.data_dir].read_bytes()).hexdigest()
    if digest != json.loads((run/"run.jsonl").read_text().splitlines()[0])["task"]["data_sha256"]:
        raise ValueError("Reference bank changed")
    assert pi.tail == 6 and pi.norm == "ln1p" and pi.activation == "silu" and pi.obs_norm is None
    last = np.asarray(env.ref_last)
    i = np.arange(len(last))
    features = np.asarray(env.goal_feat)
    def goals(frames):
        ids = np.minimum(frames[:,None]+np.arange(10),last[frames,None])
        return features[ids].reshape(len(frames),-1)
    z = np.concatenate([np.tanh(_mlp(pi.enc, goals(i[j:j+4096]), _silu, pi.norm))
                        for j in range(0,len(i),4096)])
    base = np.asarray(env.ref_qpos)[np.minimum(i+1,last),7:]
    quat = np.asarray(env.ref_body_quat)[:,env.anchor_k]
    rotations = Rotation.from_quat(quat, scalar_first=True).as_matrix().astype('f')
    nodes, weights = [], []

    def const(name, value):
        weights.append(numpy_helper.from_array(np.asarray(value, 'f'), name))
        return name

    def op(kind, name, *inputs, **attrs):
        nodes.append(h.make_node(kind, inputs, [name], **attrs))
        return name

    code = op("Gather", "code", const("embeddings", z), "frame")
    target = op("Gather", "base", const("setpoints", base), "frame")
    ref = op("Gather", "ref", const("orientations", rotations[:,:,:2]), "frame")
    inv = op("Transpose", "inv", "waist", perm=[0,2,1])
    rel = op("MatMul", "relative", inv, ref)
    tail = op("Flatten", "tail", op("Transpose", "columns", rel, perm=[0,2,1]))
    x = op("Concat", "input", code, op("Flatten", "flat", "history"), tail, axis=1)
    for j, layer in enumerate(pi.dec):
        w, b = layer[:2]
        end = j == len(pi.dec)-1
        x = op("Gemm", "action" if end else f"h{j}", x, const(f"w{j}", w), const(f"b{j}", b))
        if not end:
            x = op("LayerNormalization", f"ln{j}", x, const(f"g{j}", layer[2]), const(f"beta{j}", layer[3]),
                   axis=-1, epsilon=1e-5)
            x = op("Mul", f"silu{j}", x, op("Sigmoid", f"sig{j}", x))
    op("Add", "ctrl", target, op("Mul", "delta", x, const("scale", pi.action_scale)))
    tensor = h.make_tensor_value_info
    graph = h.make_graph(nodes, "OpenSprite", [tensor("history", T.FLOAT, [1,10,99]),
                         tensor("waist", T.FLOAT, [1,3,3]), tensor("frame", T.INT64, [1])],
                         [tensor(n, T.FLOAT, [1,31]) for n in ("action","ctrl")], weights)
    model = h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid("",17)])
    h.set_model_props(model, {"motion_sha256": digest, "asset_revision": robot.source.ASSET_REVISION})
    onnx.checker.check_model(model, full_check=True)
    out.mkdir(exist_ok=True, parents=True)
    onnx.save(model, out/"actor.onnx")

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(out/"actor.onnx"), options, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(49)
    errors = []
    for f in rng.integers(0,len(i),128):
        hist = rng.standard_normal((1,10,99)).astype("f")
        waist = Rotation.random(random_state=rng).as_matrix().astype("f")
        tail = (waist.T @ rotations[f])[:,:2].T.flatten()
        a = pi.act(hist.flatten(), np.r_[goals(np.array([f]))[0],tail])
        action, ctrl = session.run(None, dict(history=hist, waist=waist[None], frame=np.array([f])))
        errors.append(float(abs(action-a).max()))
        np.testing.assert_allclose(ctrl[0], pi.targets(a, base[f]), atol=2e-5)
    assert max(errors) < 2e-5
    print("Max action error", max(errors))
    np.savez_compressed(out/"reference.npz", qpos=env.ref_qpos, qvel=env.ref_qvel)
    spec = pi.spec
    spec.pop("network")
    spec.pop("format")
    spec["format"] = "opensprite.onnx/1"
    spec["observation"]["goal"] = "Encoded reference embedded in ONNX"
    spec["observation"].pop("goal_dim")
    spec["robot"].update(asset_revision=robot.source.ASSET_REVISION,
                         control_profile_sha256=robot.source.CONTROL_PROFILE_SHA256)
    spec["onnx"] = dict(sha256=hashlib.sha256((out/"actor.onnx").read_bytes()).hexdigest(),
                        bank_sha256=digest, max_action_error=max(errors),
                        reference_sha256=hashlib.sha256((out/"reference.npz").read_bytes()).hexdigest(),
                        waist="World rotation matrix of waist_yaw_link", frame="Global zero-based reference row",
                        action="Residual to feed back in history", ctrl="Position setpoints in radians")
    spec["clips"] = {name:dict(start=int(s), steps=int(n)-1) for name,s,n in zip(env.lib_names,env.starts,env.lengths)}
    (out/"contract.json").write_text(json.dumps(spec,indent=2)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("evaluation", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    export(args.evaluation, args.out)
