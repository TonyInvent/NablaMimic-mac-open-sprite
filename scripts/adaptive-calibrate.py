"""Measure the detector on unperturbed training placements over several delay regimes."""

from importlib import import_module
from concurrent.futures import ProcessPoolExecutor
import numpy as np

api = import_module("adaptive-rise")
study = api.study


def run(i):
    env = study.Scene(api.BASE / "bundle")
    m = env.m
    delay = i % 6
    m.geom_friction[env.floor, 0] = [1.0, 0.9, 1.12][i % 3]
    d = api.mj.MjData(m)
    d.qpos[:] = study.poses[i]
    d.ctrl[:] = d.qpos[7:]
    api.mj.mj_forward(m, d)
    c = study.Controller(study.actors)
    prev = d.ctrl.copy()
    states = []
    for t in range(281):
        s = env.feedback(d, t == 0)
        u = c.step(t / 50, s, study.Pad(), d.ctrl)
        if 210 <= t <= 280:
            states.append(c.h[-1, :68].copy())
        for j in range(10):
            d.ctrl[:] = c.inner(prev if j < delay else u, d.qpos[7:], d.qvel[6:])
            api.mj.mj_step(m, d)
        prev = u
    return np.array(states)


if __name__ == "__main__":
    with ProcessPoolExecutor(6, initializer=api.init, initargs=("train", 7301)) as pool:
        states = np.array(list(pool.map(run, range(144))))
    np.save(api.OUT / "normal.npy", states)
    w, b = api.detector()
    x = np.einsum("ntd,td->nt", states, w) + b
    print(np.percentile(x.max(1), [0, 50, 90, 99, 100]), (x.max(1) > 0).sum())
