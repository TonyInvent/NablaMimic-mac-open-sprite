"""Offline push-off study for the v2.1.1 Landing Phase stack."""

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/push"
BASE = OUT / "base"
sys.path.insert(0, str(BASE))
from motion_controller.core import Controller, Models, Pad
from motion_controller.simulation import Scene
from motion_controller.scenario import scripted

# Overlapping smooth pulses vanish before the balance hold. Positive hip
# and knee coordinates have opposite signs on the two legs.
JOINTS = [0, 3, 4, 6, 9, 10]
TICKS = np.arange(401)[:, None]
PULSES = np.maximum(0, 1 - ((TICKS - [228, 246, 264]) / 18) ** 2) ** 3
SCALE = np.array([5, 5, 9, 5, 5, 9])
START = 210
WR = [18, 19, 20, 25, 26, 27]


def correction(params):
    result = np.zeros((401, 31))
    result[:, JOINTS] = PULSES @ np.deg2rad(np.reshape(params, (3, 6)))
    return result


def forward(d, root):
    side = d.xmat[root].reshape(3, 3)[:2, 1]
    return np.array([side[1], -side[0]]) / max(1.0e-6, np.linalg.norm(side))


def offsets(d, root, feet):
    f = forward(d, root)
    center = d.geom_xpos[feet, :2].mean(axis=0)
    return (d.qpos[:2] - center) @ f, (d.subtree_com[root, :2] - center) @ f


def init(split, seed, placements=None):
    global actors, poses, nominal, samples, key
    actors = Models(BASE / "bundle")
    if placements is not None:
        poses = np.load(placements)
    elif split == "fresh":
        poses = np.load(OUT / "fresh.npy")
    else:
        poses = np.load(ROOT / f"runs/recovery/{split}.npy")
    nominal = actors.p["delta"].copy()
    samples = {}
    key = seed


def advance(m, d, c, prior, t, lag, sequence=False):
    s = env.feedback(d, t == 0)
    cmd = c.step(t / 50, s, scripted(t) if sequence else Pad(), d.ctrl)
    req = np.clip(c.inner(cmd, s.q, s.dq), low, high)
    d.ctrl[:] = prior
    mj.mj_step(m, d, nstep=lag)
    d.ctrl[:] = req
    mj.mj_step(m, d, nstep=10 - lag)
    return req


def snapshot(i):
    global env, low, high
    rng = np.random.default_rng([key, i])
    env = Scene(BASE / "bundle")
    m = env.m
    feet = sorted(env.feet)
    low, high = actors.p["ranges"].T + np.array([[0.05], [-0.05]])
    m.geom_friction[env.floor, 0] = rng.uniform(0.82, 1.19)
    cap = rng.choice([5, 10, 15])
    m.actuator_forcerange[13] = m.jnt_actfrcrange[14] = [-cap, cap]
    m.body_mass[env.root] *= rng.uniform(0.95, 1.05)
    m.body_ipos[env.root] += rng.uniform(-0.009, 0.009, 3)
    m.dof_armature[[26, 33]] = rng.choice([0.001, 0.0025, 0.005, 0.005])
    tc, mu = rng.uniform(0.008, 0.022), rng.uniform(0.65, 1.35)
    for j in range(m.ngeom):
        if "wrist" in m.geom(j).name:
            m.geom_solref[j, 0] = tc
            m.geom_friction[j, 0] = mu
    mj.mj_setConst(m, mj.MjData(m))
    d = mj.MjData(m)
    d.qpos[:] = poses[i]
    d.ctrl[:] = d.qpos[7:]
    mj.mj_forward(m, d)
    delay = rng.choice([5, 6, 6, 6, 7])
    lag = delay + rng.choice([-1, 0, 1], size=3500, p=[0.06, 0.88, 0.06])
    kick = int(rng.integers(229, 253))
    speed = rng.uniform(0.22, 0.55)
    spin = rng.uniform(0, 0.8)
    c = Controller(actors)
    prev = d.ctrl.copy()
    for t in range(START):
        prev = advance(m, d, c, prev, t, lag[t])
    return env, d, c, prev, feet, lag, kick, speed, spin


def trial(job, record=None):
    global env
    i, params, stress, mode = job
    if i not in samples:
        samples[i] = snapshot(i)
    env, initial, cached, prev, feet, lag, kick, speed, spin = samples[i]
    m = env.m
    # Fork the dynamics and the policy history at tick 210 before either trial diverges.
    d = copy.copy(initial)
    c = copy.copy(cached)
    c.h = cached.h.copy()
    actors.p["delta"][:] = nominal + correction(params)
    status = "incomplete"
    end = {"fit": 315, "dev": 405, "balance": 850, "sequence": 3500}[mode]
    rows = []
    peak = wrist = 0
    walk = None
    dance = 0
    for t in range(START, end):
        if t == kick and stress:
            d.qvel[:2] -= forward(d, env.root) * speed
            d.qvel[4] -= spin
            mj.mj_forward(m, d)
        if record is not None:
            record.append(d.qpos.copy())
        if 230 <= t < 291 and t % 2 == 0:
            hip, com = offsets(d, env.root, feet)
            rows.append([hip, com, d.qpos[2], d.xmat[env.root, 8]])
        if t <= 320:
            peak = max(peak, np.max(abs(d.qvel[6:]) / actors.p["speed"]))
            q = d.qpos[7:]
            lo, hi = actors.p["ranges"].T
            wrist = max(wrist, np.max(np.maximum(lo - q, q - hi)[WR]))
        if c.mode == "VELOCITY" and walk is None:
            walk = t
        if c.mode == "DANCE":
            dance += 1
        if mode == "balance" and walk and t >= walk + 100:
            status = "balance" if c.still >= 20 else "unsettled"
            break
        try:
            prev = advance(m, d, c, prev, t, lag[t], mode == "sequence")
        except RuntimeError as exc:
            status = str(exc)
            break
    else:
        if (
            mode == "sequence"
            and dance == 960
            and c.mode == "VELOCITY"
            and c.still >= 20
        ):
            status = "sequence"
        if mode in ("dev", "fit") and c.streak >= 20:
            status = "upright"
    a = np.array(rows)
    hip, com, z, tilt = a[10:26].T
    loss = (
        3 * np.mean(np.maximum(0, -hip - 0.11))
        + 6 * np.mean(np.maximum(0, -com + 0.02))
        + 3 * np.mean(np.maximum(0, com - 0.11))
        + 3 * np.mean(np.maximum(0, 0.42 - z))
        + max(0, 0.45 - d.qpos[2]) * 3
        + max(0, 0.96 - d.xmat[env.root, 8]) * 2
        + 0.035 * min(8, np.linalg.norm(d.qvel[3:6]))
        + 0.4 * max(0, 1 - c.streak / 25)
        + 1.0 * max(0, peak - 0.92)
        + 2 * wrist
    )
    return dict(
        index=i,
        stress=stress,
        status=status,
        loss=float(loss),
        hip_min_m=float(hip.min()),
        com_min_m=float(com.min()),
        height_5_4=float(a[20, 2]),
        com_5_2=float(a[15, 1]),
        speed_ratio=float(peak),
        wrist_deg=float(np.rad2deg(wrist)),
        kick=kick,
        speed=speed,
        spin=spin,
        confirmed=c.up or None,
        walk=walk,
        end_tick=t,
        dance_frames=dance,
        final_still=c.still,
        final_mode=c.mode,
    )


def search(pool):
    rng = np.random.default_rng(9001)
    mean = np.zeros((3, 6))
    std = SCALE * np.full((3, 6), 0.65)
    with (OUT / "search.jsonl").open("x") as f:
        for g in range(12):
            poseset = rng.choice(144, 14, replace=False)
            pop = np.clip(
                rng.normal(mean, std, (22, 3, 6)), -1.65 * SCALE, 1.65 * SCALE
            )
            pop[:2] = [mean, np.zeros_like(mean)]
            jobs = [
                (int(i), x, j < 10, "fit") for x in pop for j, i in enumerate(poseset)
            ]
            results = list(pool.map(trial, jobs))
            loss = np.asarray([x["loss"] for x in results]).reshape(len(pop), -1)
            score = (
                loss.mean(1)
                + 0.15 * np.max(loss, 1)
                + 0.035 * np.mean((pop / SCALE) ** 2, (1, 2))
            )
            order = score.argsort()
            elite = pop[order[:6]]
            mean = 0.75 * elite.mean(0) + 0.25 * mean
            std = np.maximum(0.13 * SCALE, 0.65 * elite.std(0) + 0.35 * std)
            print(g, score[:2].round(3), score.min().round(3), flush=True)
            print(
                json.dumps(dict(mean=mean.tolist(), best=elite[0].tolist())),
                file=f,
                flush=True,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fit", "dev", "balance", "sequence"])
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    split, seed = dict(
        fit=("train", 9002),
        dev=("dev", 9003),
        balance=("test", 9004),
        sequence=("test", 9004),
    )[args.mode]
    if args.fresh:
        if args.mode not in ("balance", "sequence"):
            ap.error("Use fresh starts only for paired evaluation")
        split, seed = "fresh", 9201
        if not (OUT / "fresh.npy").exists():
            sys.path.append(str(ROOT))
            from sprite.rise import sample_starts

            fresh, _ = sample_starts(Scene(BASE / "bundle"), 61591, 120)
            np.save(OUT / "fresh.npy", fresh)
    with ProcessPoolExecutor(
        args.workers, initializer=init, initargs=(split, seed)
    ) as pool:
        if args.mode == "fit":
            search(pool)
        else:
            choices = {"baseline": np.zeros((3, 6))}
            if args.mode == "dev":
                runs = [
                    json.loads(line)
                    for line in (OUT / "search.jsonl").read_text().splitlines()
                ]
                assert len(runs) == 12
                for j in [1, 5, 8, 11]:
                    for which in ("mean", "best"):
                        choices[f"{which}{j}"] = np.array(runs[j][which])
                choices["half"] = choices["mean11"] * 0.5
            else:
                choices["candidate"] = np.array(
                    json.loads(
                        (ROOT / "results/rise-pushoff/angles-deg.json").read_text()
                    )
                )
            count = 64 if args.mode == "dev" else 120
            stresses = [True, False] if args.mode == "dev" else [args.mode == "balance"]
            with (OUT / f"{args.mode}{'-fresh' if args.fresh else ''}.jsonl").open(
                "x"
            ) as stream:
                for stress in stresses:
                    for name, x in choices.items():
                        results = list(
                            pool.map(
                                trial, [(i, x, stress, args.mode) for i in range(count)]
                            )
                        )
                        for row in results:
                            print(json.dumps(dict(name=name, **row)), file=stream)
                        stream.flush()
                        print(
                            stress,
                            name,
                            sum(
                                r["status"] in ("upright", "balance", "sequence")
                                for r in results
                            ),
                            np.round(
                                [
                                    np.mean([r[k] for r in results])
                                    for k in (
                                        "loss",
                                        "hip_min_m",
                                        "com_min_m",
                                        "height_5_4",
                                        "speed_ratio",
                                    )
                                ],
                                3,
                            ),
                            sum(r["speed_ratio"] > 1 for r in results),
                            sum(r["wrist_deg"] > 0 for r in results),
                            flush=True,
                        )
