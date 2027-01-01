"""Device-free checks using previous bus schedules and historical measured restarts."""

import sys, importlib.util, importlib, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/adapt"
REPORT = ROOT / "results/adaptive-rise"


def load(module):
    spec = importlib.util.spec_from_file_location(
        module, ROOT / "scripts" / (module + ".py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def setup():
    global timing, old, models, controllers
    sys.argv = ["diag", str(ROOT / "runs/v2/unpacked")]
    old = load("analyze-rise-00PvNakb")
    timing = load("pushoff-timing")
    sys.path.insert(0, str(OUT))
    models = {}
    controllers = {}
    for name in ("base", "candidate"):
        core = importlib.import_module(name + ".motion_controller.core")
        models[name] = core.Models(OUT / name / "bundle")
        controllers[name] = core.Controller
    timing.OUT = OUT
    timing.init(models)
    timing.Controller = controllers["base"]


def restart(job):
    variant, start, v, mu = job
    old.BUNDLE = OUT / variant / "bundle"
    old.models = models[variant]
    old.Controller = controllers[variant]
    old.p = old.models.p
    old.scene = old.Scene(old.BUNDLE)
    old.m = old.scene.m
    r, _ = old.trial(("hold", "last", mu, "v2", 0.005, 20, start, v, -1))
    r.update(variant=variant, gain="8/0.35")
    return r


def schedule(job):
    return timing.run(job)


if __name__ == "__main__":
    with ProcessPoolExecutor(5, initializer=setup) as pool:
        for name, fn, jobs in [
            (
                "schedules",
                schedule,
                [(variant, i) for i in range(120) for variant in ("base", "candidate")],
            ),
            (
                "restarts",
                restart,
                [
                    (variant, t, v, mu)
                    for t in range(210, 271, 10)
                    for v in (0, 0.5, 1)
                    for mu in (0.85, 1, 1.15)
                    for variant in ("base", "candidate")
                ],
            ),
        ]:
            with (REPORT / (name + ".jsonl")).open("x") as f:
                for row in pool.map(fn, jobs):
                    print(json.dumps(row), file=f, flush=True)
