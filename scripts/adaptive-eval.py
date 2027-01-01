"""Paired evaluation on the frozen Toe Clearance V1 bundle and new placements."""

from concurrent.futures import ProcessPoolExecutor
import json, importlib, sys
from pathlib import Path
import numpy as np
import onnxruntime as ort

api = importlib.import_module("adaptive-rise")
a = api.study
OUT = api.OUT
REPORT = api.ROOT / "results/adaptive-rise"


def init(split):
    global policies
    api.init(split, 7412 if split == "confirm" else 7421)
    policies = {"baseline": api.actor, "fixed": api.actor}
    for role, path in [("adaptive", "candidate"), ("feedback", "feedback/candidate")]:
        if not (OUT / path / "bundle/rise.onnx").exists():
            continue
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        policies[role] = ort.InferenceSession(
            str(OUT / path / "bundle/rise.onnx"),
            options,
            providers=["CPUExecutionProvider"],
        )


class Recorder:
    def __init__(self, name):
        self.name = name
        self.prep = (
            a.correction(json.loads((REPORT / "angles-deg.json").read_text())[:3])
            if name == "adaptive"
            else np.zeros((401, 31))
        )
        self.changed = []
        self.offset = []
        self.max_step = 0.0
        self.last = np.zeros(31)

    def run(self, keys, obs):
        y = policies[self.name].run(keys, obs)
        frame = int(obs["frame"][0])
        if 161 <= frame <= 232:
            ref = api.actor.run(keys, obs)
            if not np.array_equal(ref[0], y[0]):
                raise ValueError("Raw action changed")
            delta = y[1][0] - ref[1][0]
            self.max_step = max(self.max_step, float(np.max(np.abs(delta - self.last))))
            self.last = delta
            if np.max(np.abs(delta - self.prep[frame + 50])) > 1e-6:
                self.changed.append(frame + 50)
                self.offset.append(float(np.max(np.abs(delta))))
        return y


def run(job, record=None):
    i, name, mode = job
    mon = Recorder(name)
    a.actors.rise = mon if name in ("adaptive", "feedback") else policies[name]
    result = a.trial(
        (i, api.FIXED if name == "fixed" else api.ZERO, mode == "balance", mode), record
    )
    if name in ("adaptive", "feedback"):
        result.update(
            first_trigger=min(mon.changed, default=None),
            active=len(mon.changed),
            peak_adjustment_deg=float(np.rad2deg(max(mon.offset, default=0))),
            peak_step_deg=float(np.rad2deg(mon.max_step)),
        )
    return dict(name=name, **result)


def generate(split):
    sys.path.append(str(api.ROOT))
    from sprite.rise import sample_starts

    path = OUT / (split + ".npy")
    poses, _ = sample_starts(
        a.Scene(api.BASE / "bundle"), 79381 if split == "confirm" else 79384, 120
    )
    if path.exists():
        np.testing.assert_array_equal(poses, np.load(path))
    else:
        np.save(path, poses)


if __name__ == "__main__":
    split = sys.argv[1]
    generate(split)
    names = sys.argv[2:]
    REPORT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(7, initializer=init, initargs=(split,)) as pool:
        for mode in ["balance", "sequence"]:
            for name in names:
                with (REPORT / f"{split}-{name}-{mode}.jsonl").open("x") as f:
                    rows = []
                    for r in pool.map(run, [(i, name, mode) for i in range(120)]):
                        print(json.dumps(r), file=f, flush=True)
                        rows.append(r)
                    print(
                        split,
                        mode,
                        name,
                        sum(r["walk"] is not None for r in rows),
                        sum(r["status"] == mode for r in rows),
                        sum(r.get("active", 0) > 0 for r in rows),
                        flush=True,
                    )
