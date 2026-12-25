"""Fit the v2 rise output layer on synthetic MuJoCo recoveries. No hardware traces."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
import mujoco as mj

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/recovery"
V2 = ROOT / "runs/v2/unpacked"
B = V2 / "bundle"
BASE = B / "rise.onnx"
CKPT = ROOT / "runs/v2/lafan40/ckpt/actor_001000.npz"
sys.path.insert(0, str(V2))
from motion_controller.core import Models, Controller, Pad
from motion_controller.simulation import Scene
from motion_controller.scenario import scripted

WR = np.array([18, 19, 20, 25, 26, 27])
SEEDS = dict(train=42051, dev=42052, test=42053)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def options():
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    opt.inter_op_num_threads = 1
    opt.log_severity_level = 3
    return opt


def session(path):
    return ort.InferenceSession(
        str(path), options(), providers=["CPUExecutionProvider"]
    )


class Features:
    def __init__(self):
        net = onnx.load(BASE)
        net.graph.output.append(
            onnx.helper.make_tensor_value_info(
                "silu3", onnx.TensorProto.FLOAT, [1, 256]
            )
        )
        self.net = ort.InferenceSession(
            net.SerializeToString(), options(), providers=["CPUExecutionProvider"]
        )

    def run(self, keys, inputs):
        action, ctrl, self.last = self.net.run(None, inputs)
        return action, ctrl


def init(split, record=False):
    global actors, poses, extract, cache, group
    group = split
    actors = Models(B)
    poses = np.load(RUN / (split + ".npy"))
    extract = Features() if record else None
    cache = {"base": extract or actors.rise}


def policy(tag):
    if tag not in cache:
        cache[tag] = session(RUN / "models" / (tag + ".onnx"))
    return cache[tag]


def rollout(job, video=None):
    idx, tag, profile, stress, sequence, companions = job
    rng = np.random.default_rng([SEEDS[group], idx])
    scene = Scene(B)
    m = scene.m
    p = {k: v.copy() for k, v in actors.p.items()}
    if profile != "v2":
        ids = WR if profile != "roll" else WR[[2, 5]]
        kp, kd = (10, 0.30) if profile == "light" else (8, 0.35)
        p["kp"][ids] = m.actuator_gainprm[ids, 0] = kp
        p["kd"][ids] = kd
        m.actuator_biasprm[ids, 1:3] = [-kp, -kd]
    local = SimpleNamespace(
        p=p,
        rise=policy(tag),
        walk=actors.walk,
        dance=actors.dance,
        limit_wrist_yaw=True,
    )
    if companions:
        for k, f in [
            ("walk", "walk/actor/policy.onnx"),
            ("dance", "dance/actor/pocket_funk_floor.onnx"),
        ]:
            if k == "dance" and not sequence:
                continue
            if k not in cache:
                cache[k] = session(RUN / f)
            setattr(local, k, cache[k])
    delay = int(rng.choice([5, 6, 6, 6, 7]))
    friction = rng.uniform(0.82, 1.19)
    yaw_cap = float(rng.choice([5, 10, 15]))
    inertia = float(rng.choice([0.001, 0.0025, 0.005, 0.005]))
    m.geom_friction[scene.floor, 0] = friction
    m.actuator_forcerange[13] = m.jnt_actfrcrange[14] = [-yaw_cap, yaw_cap]
    m.dof_armature[6 + WR[[2, 5]]] = inertia
    m.body_mass[scene.root] *= rng.uniform(0.95, 1.05)
    m.body_ipos[scene.root] += rng.uniform(-0.009, 0.009, 3)
    wrist_time = rng.uniform(0.008, 0.022)
    wrist_mu = rng.uniform(0.65, 1.35)
    for j in range(m.ngeom):
        if "wrist" in m.geom(j).name:
            m.geom_solref[j, 0] = wrist_time
            m.geom_friction[j, 0] = wrist_mu
    mj.mj_setConst(m, mj.MjData(m))
    d = mj.MjData(m)
    d.qpos[:] = poses[idx]
    d.ctrl[:] = d.qpos[7:]
    mj.mj_forward(m, d)
    c = Controller(local)
    prev = d.ctrl.copy()
    lo, hi = p["ranges"].T
    first = transfer = walk = None
    status = "incomplete"
    kick = int(rng.integers(220, 266))
    push = rng.uniform([-0.28, -0.28, -0.52], [0.28, 0.28, 0.06])
    spin = rng.uniform(-0.85, 0.85, 3)
    jitter = rng.choice([-1, 0, 1], size=850, p=[0.06, 0.88, 0.06])
    if extract:
        features = []
        cmds = []
        projected = []
    height = tilt = extension = sat = bilateral = 0
    vpeak = excess = wr_excess = 0.0
    wrists = []
    forward = []
    after = []
    dance = 0
    limit = 3500 if sequence else 850
    for t in range(limit):
        if stress and t == kick:
            d.qvel[:3] += push
            d.qvel[3:6] += spin
            mj.mj_forward(m, d)
        if video is not None:
            video.append(d.qpos.copy())
        s = scene.feedback(d, t == 0)
        if s.upright and first is None:
            first = t
        try:
            u = c.step(t / 50, s, scripted(t) if sequence else Pad(), d.ctrl)
        except RuntimeError as e:
            status = str(e)
            break
        req = np.clip(c.inner(u, s.q, s.dq), lo + 0.05, hi - 0.05)
        if extract and t < 400:
            features.append(extract.last[0].copy())
            cmds.append(u)
            projected.append(req)
        if 250 <= t <= 280:
            height += d.qpos[2] / 31
            tilt += np.linalg.norm(s.gyro) / 31
            extension += s.q[3] / 31
            sat += int(abs(u[3] - req[3]) > 1e-5)
            bilateral += int(
                {
                    int(g)
                    for contact in d.contact
                    if scene.floor in contact.geom
                    for g in contact.geom
                    if g != scene.floor
                }
                == scene.feet
            )
        if 350 <= t < 450:
            wrists.append(s.dq[[20, 27]])
        if c.mode == "TRANSFER" and transfer is None:
            transfer = t
        if c.mode == "VELOCITY" and walk is None:
            walk = t
        if not sequence and walk is not None and t >= walk + 100:
            status = "balance" if c.still >= 20 else "unsettled"
            break
        if c.mode == "DANCE":
            dance += 1
        if 950 <= t < 1000:
            forward.append(float(s.root[:2, 0] @ d.qvel[:2]))
        if 3150 <= t < 3200:
            after.append(float(s.root[:2, 0] @ d.qvel[:2]))
        vpeak = max(vpeak, float(np.max(abs(s.dq) / p["speed"])))
        if t >= 50:
            out = np.maximum(lo - s.q, s.q - hi)
            excess = max(excess, float(out.max()))
            wr_excess = max(wr_excess, float(out[WR].max()))
        # Hold the bounded setpoint between coherent 50 Hz sends. MuJoCo computes PD at 500 Hz.
        lag = delay + (int(jitter[t]) if t < len(jitter) else 0)
        d.ctrl[:] = prev
        mj.mj_step(m, d, nstep=lag)
        d.ctrl[:] = req
        mj.mj_step(m, d, nstep=10 - lag)
        prev = req
        if t >= 350 and d.qpos[2] < 0.16:
            status = "fallen"
            break
    if (
        t == 3499
        and dance == 960
        and c.mode == "VELOCITY"
        and c.still >= 20
        and np.mean(forward) > 0.15
        and np.mean(after) > 0.15
    ):
        status = "sequence"
    if extract:
        np.savez(
            RUN / "data" / f"{idx:03d}.npz",
            x=np.asarray(features, "f"),
            u=np.asarray(cmds, "f"),
            bounded=np.asarray(projected, "f"),
        )
    return dict(
        index=idx,
        tag=tag,
        profile=profile,
        stress=stress,
        companions=companions,
        delay_ms=delay * 2,
        mu=friction,
        armature=inertia,
        yaw_cap=yaw_cap,
        kick=kick if stress else None,
        first=first,
        confirmed=c.up or None,
        transfer=transfer,
        walk=walk,
        status=status,
        stop=t,
        height=height,
        omega=tilt,
        knee=extension,
        knee_clipped=sat,
        both=bilateral,
        roll_rms=float(np.mean(np.square(wrists)) ** 0.5) if wrists else None,
        peak50=vpeak,
        excess_deg=float(np.rad2deg(excess)),
        wrist_deg=float(np.rad2deg(wr_excess)),
        dance=dance,
        forward=float(np.mean(forward)) if forward else None,
        after=float(np.mean(after)) if after else None,
    )


def batch(args):
    record = args.mode == "collect"
    if not 0 < args.n <= len(np.load(RUN / (args.split + ".npy"))):
        raise ValueError("Invalid split size")
    if record:
        assert (
            args.split == "train"
            and args.tags == ["base"]
            and args.profiles == ["all8"]
        )
        (RUN / "data").mkdir(exist_ok=True)
    jobs = [
        (
            i,
            k,
            profile,
            i % 2 == 1 if args.stress == "half" else args.stress == "all",
            args.sequence,
            args.companions,
        )
        for k in args.tags
        for profile in args.profiles
        for i in range(args.n)
    ]
    begin = time.monotonic()
    with (
        (RUN / (args.output + ".jsonl")).open("x") as f,
        ProcessPoolExecutor(
            args.workers, initializer=init, initargs=(args.split, record)
        ) as pool,
    ):
        for j, r in enumerate(pool.map(rollout, jobs), 1):
            print(json.dumps(r), file=f, flush=True)
            if j % args.n == 0 or j % 40 == 0:
                print(
                    j,
                    "/",
                    len(jobs),
                    r["tag"],
                    round(time.monotonic() - begin, 1),
                    flush=True,
                )


def fit():
    """Regularized actor-head regression. Preserve the unperturbed policy outside push-off."""
    rows = list(map(json.loads, (RUN / "collect.jsonl").read_text().splitlines()))
    assert len(rows) == 144 and all(
        r["tag"] == "base" and r["profile"] == "all8" for r in rows
    )
    net = onnx.load(BASE)
    weights = {v.name: v for v in net.graph.initializer}
    W = onnx.numpy_helper.to_array(weights["w4"]).copy()
    with np.load(CKPT) as data:
        for i in range(5):
            for j, key in enumerate(("w", "b", "g", "beta") if i < 4 else ("w", "b")):
                np.testing.assert_array_equal(
                    onnx.numpy_helper.to_array(weights[key + str(i)]),
                    data[f"actor/['dec'][{i}][{j}]"],
                )
    samples = []
    for i, r in enumerate(rows):
        assert r["index"] == i
        with np.load(RUN / "data" / f"{i:03d}.npz") as z:
            samples.append(dict(z))
    # Distill a phase-matched target from stable, low-rate, low-clipping successes.
    quality = lambda r: (
        r["omega"]
        + 0.06 * r["knee_clipped"]
        - 2 * r["height"]
        - 0.015 * r["both"]
        + r["knee"] * 0.2
    )
    elites = sorted(
        (
            r
            for r in rows
            if r["status"] == "balance" and r["peak50"] <= 1 and not r["wrist_deg"]
        ),
        key=quality,
    )[:32]
    teacher = np.median([samples[r["index"]]["bounded"][:315] for r in elites], axis=0)
    X = []
    Y = []
    P = []
    A = []
    for sample in samples:
        x, u, b = map(sample.get, ["x", "u", "bounded"])
        n = min(len(u), 315)
        t = np.arange(len(x))
        window = np.clip((t - 215) / 20, 0, 1) * np.clip((310 - t) / 20, 0, 1)
        mask = window[:, None]
        anchor = np.zeros_like(u)
        anchor[:n] = teacher[:n] - u[:n]
        Y.append(mask * np.clip(anchor, -0.6, 0.6))
        P.append(mask * np.clip(b - u, -0.6, 0.6))
        X.append(x)
        A.append(1 + 2 * (1 - window))
    x = np.concatenate(X).astype(float)
    a = np.concatenate(A)
    lhs = x.T @ (x * a[:, None])
    # Express angle corrections in actor output units.
    rhs = x.T @ np.c_[np.concatenate(Y), np.concatenate(P)] / 0.25
    scale = np.trace(lhs) / len(lhs)
    folder = RUN / "models"
    folder.mkdir(exist_ok=True)
    for damp in (0.003, 0.03):
        teacher_delta, clip_delta = np.split(
            np.linalg.solve(lhs + np.eye(256) * damp * scale, rhs), 2, axis=1
        )
        for name, weight, clip_weight, ids in [
            ("leg", 0.28, 0.12, [0, 1, 2, 3, 6, 7, 8, 9, 12]),
            ("knee", 0.52, 0.15, [3, 9]),
            ("body", 0.22, 0.1, [0, 1, 2, 3, 6, 7, 8, 9, 12, 14, 15, 17, 21, 22, 24]),
            ("clip", 0, 0.5, [0, 1, 2, 3, 6, 7, 8, 9, 12]),
        ]:
            tag = name + str(int(damp * 1000))
            change = weight * teacher_delta + clip_weight * clip_delta
            new = W.copy()
            new[:, ids] += change[:, ids]
            weights["w4"].CopyFrom(onnx.numpy_helper.from_array(new, "w4"))
            onnx.checker.check_model(net, full_check=True)
            dest = folder / (tag + ".onnx")
            onnx.save(net, dest)
            print(tag, sha(dest), float(np.linalg.norm(new - W) / np.linalg.norm(W)))
    (RUN / "training.json").write_text(
        json.dumps(
            dict(
                ema=sha(CKPT),
                base=sha(BASE),
                elite=[r["index"] for r in elites],
                rows=len(x),
                total_samples=len(samples),
                split=SEEDS,
            ),
            indent=2,
        )
    )


def head(model):
    return next(t for t in model.graph.initializer if t.name == "w4")


def bases():
    orig = onnx.numpy_helper.to_array(head(onnx.load(BASE)))
    # Learn smooth phase directions from synthetic decoder features only.
    x = []
    t = []
    for i in range(144):
        with np.load(RUN / "data" / f"{i:03d}.npz") as data:
            x.append(data["x"])
            t.extend(range(len(x[-1])))
    x = np.concatenate(x, dtype=float)
    t = np.array(t)
    pulses = np.exp(-0.5 * ((t[:, None] - np.array([235, 250, 265, 280])) / 10) ** 2)
    a = x.T @ x
    phase = np.linalg.solve(a + np.eye(256) * np.trace(a) * 0.0005 / 256, x.T @ pulses)
    basis = []
    for j in [0, 1, 3, 6, 7, 9, 12, 14, 21]:
        for g in range(3):
            b = np.zeros_like(orig)
            b[:, j] = phase[:, g] * 0.09
            basis.append(b)
    for tag in ["clip3", "knee3", "leg3"]:
        basis.append(
            onnx.numpy_helper.to_array(
                head(onnx.load(RUN / "models" / (tag + ".onnx")))
            )
            - orig
        )
    return orig, np.stack(basis)


def score(r):
    return (
        3 * (r["status"] == "balance")
        + 0.5 * (r["confirmed"] is not None)
        + 4 * r["height"]
        - 0.23 * r["omega"]
        - 0.04 * r["knee_clipped"]
        - 0.25 * r["knee"]
        + 0.01 * r["both"]
        - 0.7 * (r["peak50"] > 1)
        - min(1, max(0, r["peak50"] - 1) * 4)
        - 0.55 * (r["wrist_deg"] > 0.01)
        - min(0.3, 0.08 * r["excess_deg"])
    )


def search_trial(item):
    index, w = item
    graph = onnx.load(BASE)
    head(graph).CopyFrom(onnx.numpy_helper.from_array(w, "w4"))
    cache["search"] = ort.InferenceSession(
        graph.SerializeToString(), options(), providers=["CPUExecutionProvider"]
    )
    return [rollout((int(i), "search", "all8", True, False, True)) for i in index]


def search(args):
    rng = np.random.default_rng(73331)
    orig, directions = bases()
    mean = np.zeros(len(directions))
    mean[-3] = 0.55
    sigma = np.ones_like(mean)
    sigma[-3:] = [0.38, 0.22, 0.18]
    start = time.monotonic()
    with (
        ProcessPoolExecutor(
            args.workers, initializer=init, initargs=("train",)
        ) as pool,
        (RUN / "optim.jsonl").open("x") as f,
    ):
        for g in range(10):
            noise = rng.normal(size=(7, len(mean)))
            candidates = (
                mean + np.concatenate([noise, -noise, np.zeros((1, len(mean)))]) * sigma
            )
            indices = rng.choice(144, 14, replace=False)

            def weights(coef):
                return orig + np.einsum("i,ijk->jk", coef, directions).astype("f")

            trials = list(
                pool.map(search_trial, [(indices, weights(c)) for c in candidates])
            )
            reward = np.array([np.mean([score(r) for r in batch]) for batch in trials])
            top = candidates[reward.argsort()[-4:]]
            mean = 0.3 * mean + 0.7 * top.mean(0)
            sigma = np.maximum(0.03, 0.7 * sigma + 0.3 * top.std(0))
            graph = onnx.load(BASE)
            head(graph).CopyFrom(onnx.numpy_helper.from_array(weights(mean), "w4"))
            onnx.save(graph, RUN / "models" / f"opt{g:02d}.onnx")
            print(
                json.dumps(
                    dict(
                        generation=g,
                        indices=indices.tolist(),
                        reward=reward.tolist(),
                        mean=mean.tolist(),
                        sigma=sigma.tolist(),
                        success=[
                            sum(r["status"] == "balance" for r in b) for b in trials
                        ],
                    )
                ),
                file=f,
                flush=True,
            )
            print(
                g,
                reward.max(),
                reward.mean(),
                round(time.monotonic() - start, 1),
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["collect", "eval", "fit", "search"])
    ap.add_argument("--split", default="train", choices=SEEDS)
    ap.add_argument("--n", type=int, default=144)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tags", nargs="+", default=["base"])
    ap.add_argument(
        "--profiles",
        nargs="+",
        default=["all8"],
        choices=["all8", "roll", "v2", "light"],
    )
    ap.add_argument("--output", default="collect")
    ap.add_argument("--stress", choices=["none", "half", "all"], default="half")
    ap.add_argument("--sequence", action="store_true")
    ap.add_argument("--companions", action="store_true")
    args = ap.parse_args()
    if args.mode == "fit":
        fit()
    elif args.mode == "search":
        search(args)
    else:
        batch(args)


if __name__ == "__main__":
    main()
