"""Optimize a small preparatory movement and the feedback response together."""

import importlib, sys, json
import numpy as np
from concurrent.futures import ProcessPoolExecutor

a = importlib.import_module("adaptive-rise")
OUT = a.OUT
seed = np.array(json.loads((OUT / "search.jsonl").read_text().splitlines()[10])["mean"])


def simulate(job):
    i, x, stress, mode = job
    a.study.actors.p["delta"][:] = a.study.nominal + a.study.correction(x[:3])
    return a.run_trial((i, x[3:], stress, mode))


def search(pool):
    rng = np.random.default_rng(884)
    mean = np.vstack((a.FIXED, seed * 0.48))
    width = np.repeat(np.array([1.4, 1.3, 0.75, 2.0, 2.0, 1.0])[:, None], 6, axis=1)
    cap = np.repeat(np.array([4.0, 3.5, 2.0, 5.0, 5.0, 3.0])[:, None], 6, axis=1)
    with (OUT / "blend.jsonl").open("x") as f:
        for g in range(15):
            ids = rng.choice(144, 20, replace=False)
            xs = np.clip(rng.normal(mean, width, (20, 6, 6)), -cap, cap)
            xs[:2] = [mean, np.vstack([a.FIXED, a.ZERO])]
            jobs = [(int(i), x, j < 16, "fit") for x in xs for j, i in enumerate(ids)]
            r = np.array(list(pool.map(simulate, jobs))).reshape(len(xs), len(ids), -1)
            loss = (
                r[:, :, 0]
                + 0.7 * (1 - r[:, :, 1])
                + 1.5 * np.maximum(0, r[:, :, 4] - 0.94)
                + 2 * r[:, :, 5]
            )
            score = (
                loss.mean(1)
                + 0.09 * loss.max(1)
                + 0.004 * np.mean(xs[:, :3] ** 2, (1, 2))
                + 0.001 * np.mean(xs[:, 3:] ** 2, (1, 2))
            )
            best = score.argsort()[:6]
            mean = 0.8 * xs[best].mean(0) + 0.2 * mean
            width = np.maximum(0.35, 0.63 * xs[best].std(0) + 0.37 * width)
            print(
                g,
                score[:2].round(2),
                score.min().round(2),
                r[:2, :, 1].sum(1),
                flush=True,
            )
            print(
                json.dumps(dict(mean=mean.tolist(), best=xs[best[0]].tolist())),
                file=f,
                flush=True,
            )


def dev(pool):
    gens = [json.loads(line) for line in (OUT / "blend.jsonl").read_text().splitlines()]
    variants = {
        "baseline": np.vstack([a.ZERO, a.ZERO]),
        "fixed": np.vstack([a.FIXED, a.ZERO]),
        "reactive": np.vstack([a.ZERO, seed]),
        "start": np.vstack([a.FIXED, 0.48 * seed]),
    }
    for i in [3, 7, 11, 14]:
        for k in ["mean", "best"]:
            variants[k + str(i)] = np.array(gens[i][k])
    for stress in [True, False]:
        for name, x in variants.items():
            r = np.array(
                list(pool.map(simulate, [(i, x, stress, "dev") for i in range(64)]))
            )
            print(
                stress,
                name,
                int(sum(r[:, 1])),
                sum(r[:, 4] > 1),
                sum(r[:, 5] > 0),
                np.mean(r[:, 0]).round(3),
                sum(r[:, 6] > 0),
                flush=True,
            )


if __name__ == "__main__":
    fit = sys.argv[1] == "fit"
    with ProcessPoolExecutor(
        9, initializer=a.setup, initargs=("train", 7351) if fit else ("dev", 7352)
    ) as pool:
        search(pool) if fit else dev(pool)
