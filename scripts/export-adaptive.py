"""Build a new, offline-only rise package from the verified Toe Clearance V1 bundle."""

import hashlib, importlib, json, shutil, subprocess, sys, tarfile
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort

api = importlib.import_module("adaptive-rise")
BASE, OUT = api.BASE, api.OUT
REPORT = api.ROOT / "results/adaptive-rise"
EXPECTED = "10912c96ecbc5c73853c6eff0ed746bbf76dcc9b3b92ef5bdf897404a1d537a3"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def detector():
    with np.load(REPORT / "detector.npz") as z:
        return z["weights"], z["bias"]


def export(source, dest, params):
    net = onnx.load(source)
    g = net.graph
    if g.node[-1].output[0] != "ctrl":
        raise ValueError("Expected Recovery 09")
    g.node[-1].output[0] = "original_ctrl"
    w, b = detector()
    wave = np.zeros((350, 31), dtype=np.float32)
    wave[:, api.JOINTS] = api.pulses[50:400] @ np.deg2rad(params[3:])
    # The timing outside the correction window must be an exact identity.
    wave[:180] = 0
    wave[225:] = 0

    def const(name, x, kind=np.float32):
        g.initializer.append(numpy_helper.from_array(np.asarray(x, dtype=kind), name))

    def op(kind, out, *inputs, **kwargs):
        g.node.append(helper.make_node(kind, list(inputs), [out], **kwargs))

    prep = api.study.correction(params[:3])[50:400]
    if not np.isfinite(params).all() or max(
        abs(prep).max(), abs(prep + wave).max()
    ) >= np.deg2rad(7.5):
        raise ValueError("Correction outside the study envelope")
    const("preparation", prep)
    const("gain_W", w)
    const("gain_b", b)
    const("offset_wave", wave)
    const("fade", api.TAPER)
    for k, v in [("first_col", [0]), ("last_col", [68]), ("feature_axis", [2])]:
        const(k, v, np.int64)
    for k, v in [("lower_gain", 0), ("upper_gain", 1), ("scale_gain", 60)]:
        const(k, v)
    op("Slice", "sensors", "history", "first_col", "last_col", "feature_axis")
    for field in ("gain_W", "gain_b", "offset_wave", "preparation"):
        op("Gather", field + "_t", field, "frame", axis=0)
    op("Mul", "weighted", "sensors", "gain_W_t")
    op("ReduceSum", "estimate", "weighted", "feature_axis", keepdims=0)
    op("Add", "excess", "estimate", "gain_b_t")
    op("Mul", "relative_risk", "excess", "scale_gain")
    op("Clip", "bounded", "relative_risk", "lower_gain", "upper_gain")
    op("Mul", "smoothed", "bounded", "fade")
    op("ReduceMax", "assist", "smoothed", axes=[1], keepdims=1)
    op("Mul", "offset", "offset_wave_t", "assist")
    op("Add", "combined", "preparation_t", "offset")
    op("Add", "ctrl", "original_ctrl", "combined")
    onnx.checker.check_model(net, full_check=True)
    onnx.save(net, dest)


def check(source, dest, params):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    old, new = [
        ort.InferenceSession(str(p), opt, providers=["CPUExecutionProvider"])
        for p in [source, dest]
    ]

    def signature(model):
        return [
            (node.name, node.shape, node.type)
            for node in model.get_inputs() + model.get_outputs()
        ]

    assert signature(old) == signature(new)
    api.weights, api.bias = detector()
    api.actor = old
    ref = api.Gated(params[3:])
    prep = api.study.correction(params[:3])
    rng = np.random.default_rng(1708)
    error = 0.0
    for i in range(350):
        obs = dict(
            history=rng.normal(0, 0.35, (1, 10, 99)).astype("f"),
            waist=np.eye(3, dtype="f")[None],
            frame=np.array([i], np.int64),
        )
        raw, ctrl = old.run(None, obs)
        y, z = new.run(None, obs)
        np.testing.assert_array_equal(y, raw)
        np.testing.assert_array_equal(
            np.delete(ctrl, api.JOINTS, 1), np.delete(z, api.JOINTS, 1)
        )
        if not 161 <= i <= 231:
            np.testing.assert_array_equal(ctrl, z)
        assert np.max(np.abs(z - ctrl)) < np.deg2rad(7.5)
        error = max(error, float(np.max(abs(z - ref.run(None, obs)[1] - prep[i + 50]))))
    assert error < 1e-5
    print("350-frame parity, max absolute error", error, flush=True)


def build():
    src = BASE / "SHA256SUMS"
    if sha(src) != EXPECTED:
        raise ValueError("Wrong Toe Clearance V1 stack")
    dest = OUT / "candidate"
    dest.mkdir()
    for line in src.read_text().splitlines():
        digest, name = line.split()
        if sha(BASE / name) != digest:
            raise ValueError(name)
        if name in [
            "README.md",
            "summary.json",
            "bundle/replay.npz",
            "bundle/rise.onnx",
        ]:
            continue
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(BASE / name, dest / name)
    b = dest / "bundle"
    params = np.array(json.loads((REPORT / "angles-deg.json").read_text()))
    export(BASE / "bundle/rise.onnx", b / "rise.onnx", params)
    check(BASE / "bundle/rise.onnx", b / "rise.onnx", params)
    meta = json.loads((b / "manifest.json").read_text())
    meta["actors"]["rise.onnx"] = sha(b / "rise.onnx")
    meta["adaptive_rise"] = dict(
        parent=EXPECTED, hardware_qualified=False, angles_deg=params.tolist()
    )
    (b / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    (dest / "motion_controller/candidate_pins.py").write_text(
        f"ACTORS = {meta['actors']!r}\nPROFILE = {meta['control_profile_sha256']!r}\n"
    )
    w = json.loads((b / "walking.json").read_text())
    w["replay_source"] = "Adaptive rise with MacMimic Toe Clearance V1 in MuJoCo"
    (b / "walking.json").write_text(json.dumps(w, indent=2) + "\n")
    (dest / "README.md").write_text(
        "# Adaptive rise with MacMimic Toe Clearance V1\n\nOffline simulation only. "
        "Use the v2.1.1 Python environment. Run `shasum -a 256 -c SHA256SUMS`, "
        "then `bash opensprite-motion.sh --replay` or `bash opensprite-motion.sh --sim`. "
        "Hardware qualification is pending. This bundle has no motor transport.\n"
    )
    for args in [["sim", "--record", "bundle/replay.npz"], ["replay"]]:
        subprocess.run(
            [sys.executable, "-B", "-m", "motion_controller.cli", "bundle", *args],
            cwd=dest,
            check=True,
        )
    files = sorted(
        p for p in dest.rglob("*") if p.is_file() and "__pycache__" not in p.parts
    )
    sums = dest / "SHA256SUMS"
    sums.write_text("".join(f"{sha(f)}  {f.relative_to(dest)}\n" for f in files))
    with tarfile.open(OUT / "adaptive-rise-offline.tar.gz", "w:gz") as z:
        for f in files + [sums]:
            z.add(f, arcname=str(f.relative_to(dest)))


def feedback_control():
    """Export the feedback-only control used for the paired comparison."""
    dest = OUT / "feedback/candidate/bundle"
    dest.mkdir(parents=True)
    p = np.array(json.loads((REPORT / "feedback-deg.json").read_text()))
    params = np.vstack([np.zeros_like(p), p])
    source = BASE / "bundle/rise.onnx"
    if (
        sha(source)
        != "4395aa42e5bcae1a94ad404c09c5fa98cb1852b945cb3192d868f62cef7cde96"
    ):
        raise ValueError("Expected Recovery 09")
    export(source, dest / "rise.onnx", params)
    check(source, dest / "rise.onnx", params)


if __name__ == "__main__":
    if sys.argv[1:] == ["--feedback-only"]:
        feedback_control()
    else:
        build()
