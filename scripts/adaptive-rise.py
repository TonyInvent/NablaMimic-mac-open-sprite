"""Train and test causal rise corrections for the offline Toe Clearance V1 stack."""

import copy, importlib.util, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/adapt"
BASE = OUT / "base"
sys.path.insert(0, str(BASE))
import motion_controller.core

spec = importlib.util.spec_from_file_location("study", ROOT / "scripts/rise-pushoff.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
study.BASE = BASE
JOINTS = study.JOINTS
N = 144
FIXED = np.array(
    json.loads((ROOT / "results/rise-pushoff/angles-deg.json").read_text())
)
ZERO = np.zeros_like(FIXED)


def init(split, seed):
    placements = OUT / (split + ".npy") if split in ("new", "confirm") else None
    study.init(split, seed, placements)
    global actor
    actor = study.actors.rise


def start(i):
    if i not in study.samples:
        study.samples[i] = study.snapshot(i)
    env, d, c, prev, feet, lag, kick, speed, spin = study.samples[i]
    study.env = env
    cc = copy.copy(c)
    cc.h = c.h.copy()
    return env, copy.copy(d), cc, prev, feet, lag, kick, speed, spin


def disturb(env, d, speed, spin):
    d.qvel[:2] -= study.forward(d, env.root) * speed
    d.qvel[4] -= spin
    mj.mj_forward(env.m, d)


def collect(i):
    rows = []
    for stress in (False, True):
        env, d, c, prev, feet, lag, kick, speed, spin = start(i)
        hist = []
        for t in range(210, 281):
            if stress and t == kick:
                disturb(env, d, speed, spin)
            hip, com = study.offsets(d, env.root, feet)
            prev = study.advance(env.m, d, c, prev, t, lag[t])
            hist.append(np.r_[c.h[-1, :68], hip, com, d.qpos[2], kick, speed])
        rows.append(hist)
    return np.array(rows)


# Learn a phase-dependent linear estimate of excess backward motion.
# No foot contacts, world velocities or disturbance flags enter the policy.
def detector():
    z = np.load(OUT / "train.npy")
    x = z[:, :, :, :68]
    nominal = np.load(OUT / "normal.npy")
    center = x[:, 0].mean(0)
    x = x - center
    w = np.zeros((71, 68))
    normal = np.zeros(71)
    for i in range(20, 54):
        # Predict short-horizon rearward displacement, relative to the normal
        # trajectory, using joint positions, velocities, gravity and gyro.
        js = np.arange(max(i - 2, 19), min(i + 3, 57))
        a = x[:, :, js].reshape(-1, 68)
        y = z[:, 0, js + 5, 69].mean(0) - z[:, :, js + 5, 69]
        # Include both recent loss of support and early dynamic response.
        age = js[None, :] + 210 - z[:, 1, 0, 71, None]
        y[:, 1] += np.where((age >= 1) & (age <= 7), 0.065 * z[:, 1, 0, 72, None], 0)
        y[:, 0] = 0
        y[:, 1][age < 0] = 0
        y = np.clip(y, -0.02, 0.08)
        sub = nominal[:, js] - center[js]
        a = np.vstack([a, sub.reshape(-1, 68)])
        y = np.r_[y.ravel(), np.zeros(sub.shape[0] * len(js))]
        reg = np.r_[
            np.full(31, 0.014), np.full(31, 0.18), np.full(3, 0.02), np.full(3, 0.004)
        ]
        v = np.linalg.solve(a.T @ a + np.diag(reg), a.T @ y.ravel())
        w[i] = v
        normal[i] = max(
            0.009,
            float(np.max(x[:, 0, i] @ v)) + 0.003,
            float(np.max((nominal[:, i] - center[i]) @ v)) + 0.003,
        )
    return w, -np.sum(center * w, axis=1) - normal


def gate_tables():
    w, b = detector()
    # At inference each frame sees the ten most recent observations.
    weights = np.zeros((350, 10, 68), np.float32)
    bias = np.zeros((350, 10), np.float32)
    for t in range(230, 275):
        weights[t - 50] = w[t - 219 : t - 209]
        bias[t - 50] = b[t - 219 : t - 209]
    return weights, bias


pulses = np.maximum(0, 1 - ((np.arange(401)[:, None] - [239, 251, 263]) / 15) ** 2) ** 3

TAPER = np.array(
    [0.25, 0.50, 0.75, 1.0, 1.0, 1.0, 1.0, 1.0, 0.75, 0.4], dtype=np.float32
)


class Gated:
    def __init__(self, params):
        self.adjust = pulses @ np.deg2rad(params)
        self.trace = []

    def run(self, keys, obs):
        raw, target = actor.run(keys, obs)
        frame = int(obs["frame"][0])
        t = frame + 50
        if 230 <= t < 275:
            x = obs["history"][0, :, :68]
            val = (x * weights[frame]).sum(1) + bias[frame]
            level = float(np.max(val))
            self.trace.append(level)
            gain = np.max(TAPER * np.clip(val * 60.0, 0.0, 1.0))
            target[0, JOINTS] += gain * self.adjust[t]
        return raw, target


def run_trial(job):
    i, params, stress, mode = job
    env, d, c, prev, feet, lag, kick, speed, spin = start(i)
    gate = Gated(params)
    c.models.rise = gate
    # The six-joint preparation, if enabled, is already in the profile.
    rows = []
    peak = wrist = 0.0
    for t in range(210, 317 if mode == "fit" else 401):
        if t == kick and stress:
            disturb(env, d, speed, spin)
        if 250 <= t <= 280 and t % 3 == 0:
            hip, com = study.offsets(d, env.root, feet)
            rows.append([hip, com, d.qpos[2], d.xmat[env.root, 8]])
        if 232 <= t < 313:
            peak = max(peak, np.max(np.abs(d.qvel[6:]) / c.p["speed"]))
            lo, hi = c.p["ranges"].T
            q = d.qpos[7:]
            wrist = max(wrist, np.max(np.maximum(lo - q, q - hi)[study.WR]))
        try:
            prev = study.advance(env.m, d, c, prev, t, lag[t])
        except RuntimeError:
            break
    hip, com, h, tilt = np.array(rows).T
    score = (
        3 * np.mean(np.maximum(0, -hip - 0.12))
        + 6 * np.mean(np.maximum(0, 0.01 - com))
        + 4 * np.mean(np.maximum(0, com - 0.10))
        + 3 * np.mean(np.maximum(0, 0.42 - h))
        + 3 * max(0, 0.45 - d.qpos[2])
        + 1.8 * max(0, 0.96 - d.xmat[env.root, 8])
        + 0.03 * min(7, np.linalg.norm(d.qvel[3:6]))
        + 0.5 * max(0, 1 - c.streak / 24)
        + 1.3 * max(0, peak - 0.92)
        + 2 * wrist
    )
    c.models.rise = actor
    return [
        score,
        c.streak >= 20,
        hip.min(),
        com.min(),
        peak,
        wrist,
        max(gate.trace),
        sum(v > 0 for v in gate.trace),
    ]


def search(pool):
    rng = np.random.default_rng(6711)
    mean = np.array(
        [
            [4.0, 5.0, 0.0, 2.0, 2.0, 3.0],
            [3.0, 4.0, 0.0, 1.0, 4.0, 2.0],
            [1.0, 0.0, 1.0, 0.0, 3.0, -1.0],
        ]
    )
    width = np.full((3, 6), 2.6)
    with (OUT / "search.jsonl").open("x") as f:
        for g in range(14):
            ids = rng.choice(N, 16, replace=False)
            pop = np.clip(rng.normal(mean, width, (20, 3, 6)), -7, 7)
            pop[:2] = [mean, ZERO]
            jobs = [(int(i), x, True, "fit") for x in pop for i in ids]
            a = np.array(list(pool.map(run_trial, jobs))).reshape(
                len(pop), len(ids), -1
            )
            score = (
                a[:, :, 0].mean(1)
                + 0.08 * a[:, :, 0].max(1)
                + 0.0015 * np.mean(pop**2, (1, 2))
            )
            order = score.argsort()
            elite = pop[order[:5]]
            mean = 0.8 * elite.mean(0) + 0.2 * mean
            width = np.maximum(0.55, 0.65 * elite.std(0) + 0.35 * width)
            print(
                g,
                score[:2].round(3),
                score.min().round(3),
                a[:2, :, 1].sum(1),
                flush=True,
            )
            print(
                json.dumps(dict(mean=mean.tolist(), best=elite[0].tolist())),
                file=f,
                flush=True,
            )


def screen(pool):
    gens = [json.loads(x) for x in (OUT / "search.jsonl").read_text().splitlines()]
    for stress in [True, False]:
        for name, params in [("base", ZERO)] + [
            (kind + str(g), gens[g][kind])
            for g in [3, 7, 10, 13]
            for kind in ["mean", "best"]
        ]:
            a = np.array(
                list(
                    pool.map(run_trial, [(i, params, stress, "dev") for i in range(64)])
                )
            )
            print(
                stress,
                name,
                int(a[:, 1].sum()),
                np.round(a[:, [0, 2, 3, 4]].mean(0), 4),
                sum(a[:, 4] > 1),
                sum(a[:, 5] > 0),
                sum(a[:, 6] > 0),
                np.mean(a[:, 7]),
                flush=True,
            )


def setup(split, seed, first_pass=False):
    global weights, bias, TAPER
    init(split, seed)
    weights, bias = gate_tables()
    if first_pass:
        TAPER = np.ones(10, dtype=np.float32)


if __name__ == "__main__":
    mode = sys.argv[1]
    split, seed = ("train", 7301) if mode in ("collect", "fit") else ("dev", 7302)
    with ProcessPoolExecutor(
        8,
        initializer=init if mode == "collect" else setup,
        initargs=(split, seed) if mode == "collect" else (split, seed, mode == "fit"),
    ) as pool:
        if mode == "collect":
            np.save(OUT / "train.npy", np.array(list(pool.map(collect, range(N)))))
        elif mode == "fit":
            search(pool)
        elif mode == "dev":
            screen(pool)
