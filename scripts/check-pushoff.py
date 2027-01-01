"""Compare frozen candidates on hardware-derived restarts and estimate relative displacement."""

import csv
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import mujoco as mj

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/push"


def load(name, script):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compare():
    sys.argv = ["diagnose", str(ROOT / "runs/v2/unpacked")]
    a = load("diag", "analyze-rise-00PvNakb.py")
    study = load("study", "rise-pushoff.py")
    # Keep the hardware trace and baseline verifier in their own import context.
    sys.path.insert(0, str(OUT))
    Models = __import__("base.motion_controller.core", fromlist=["Models"]).Models
    d = mj.MjData(a.m)
    z = np.load(OUT / "candidate/bundle/replay.npz")
    with (OUT / "geometry.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["source", "tick", "pelvis_height_m", "pelvis_forward_m", "com_forward_m"]
        )
        for name in ["00PvNakb", "nominal"]:
            for i in range(200, 301):
                if name == "00PvNakb":
                    a.observed(i, d)
                else:
                    d.qpos[:] = z["qpos"][i]
                    d.qvel[:] = z["qvel"][i]
                    mj.mj_forward(a.m, d)
                w.writerow(
                    [
                        name,
                        i,
                        d.qpos[2],
                        *study.offsets(d, a.scene.root, sorted(a.scene.feet)),
                    ]
                )
    with (OUT / "restarts.jsonl").open("w") as f:
        for variant in ["base", "candidate"]:
            a.BUNDLE = OUT / variant / "bundle"
            a.models = Models(a.BUNDLE)
            a.p = a.models.p
            a.scene = a.Scene(a.BUNDLE)
            a.m = a.scene.m
            for start in range(210, 271, 10):
                ok = 0
                for v in (0, 0.5, 1):
                    for mu in (0.85, 1, 1.15):
                        r, _ = a.trial(
                            ("hold", "last", mu, "v2", 0.005, 20, start, v, -1)
                        )
                        r.update(variant=variant, gain="8/0.35")
                        print(json.dumps(r), file=f)
                        ok += r["result"] == "balance"
                print(variant, start, ok, flush=True)


if __name__ == "__main__":
    compare()
