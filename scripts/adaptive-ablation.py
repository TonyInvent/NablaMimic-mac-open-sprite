"""Independent paired rise evaluation with the feedback term disabled as a control."""

import importlib, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import sys

ae = importlib.import_module("adaptive-eval")
a = ae.a
prep = a.correction(json.loads((ae.REPORT / "angles-deg.json").read_text())[:3])


class Preparation:
    def run(self, keys, obs):
        raw, ctrl = ae.api.actor.run(keys, obs)
        t = int(obs["frame"][0]) + 50
        return raw, ctrl + prep[t].astype("f")


def init():
    ae.init("new")
    a.key = 75483
    a.poses = np.load(ae.OUT / "repeat.npy")
    ae.policies["preparation"] = Preparation()


def run(i):
    return [
        ae.run((i, k, "balance"))
        for k in ["baseline", "fixed", "preparation", "adaptive"]
    ]


if __name__ == "__main__":
    sys.path.append(str(ae.api.ROOT))
    from sprite.rise import sample_starts

    poses, _ = sample_starts(a.Scene(ae.api.BASE / "bundle"), 71591, 240)
    np.save(ae.OUT / "repeat.npy", poses)
    with (
        ProcessPoolExecutor(7, initializer=init) as pool,
        (ae.REPORT / "repeat.jsonl").open("x") as f,
    ):
        for rows in pool.map(run, range(len(poses))):
            for r in rows:
                print(json.dumps(r), file=f, flush=True)
