"""Isolated offline profile and training entry points for the recovery experiment."""

import hashlib
import json
import runpy
import sys
from . import v2

RUN = v2.ROOT / "runs/recovery"
WRIST = (8.0, 0.35, 3.0)


def activate():
    for name in v2.OVERRIDES:
        if "wrist" in name:
            v2.OVERRIDES[name] = WRIST
    v2.DIGEST = hashlib.sha256(
        json.dumps(v2.PROFILE, sort_keys=True).encode()
    ).hexdigest()
    return v2.activate()


def starts():
    import numpy as np
    from .rise import sample_starts
    from motion_controller.simulation import Scene

    RUN.mkdir(parents=True, exist_ok=True)
    scene = Scene(v2.ROOT / "runs/v2/unpacked/bundle")
    for split, seed, size in [
        ("train", 42051, 144),
        ("dev", 42052, 64),
        ("test", 42053, 120),
    ]:
        poses, rejected = sample_starts(scene, seed, size)
        print(split, seed, len(poses), rejected, flush=True)
        np.save(RUN / f"{split}.npy", poses)


if __name__ == "__main__":
    command = sys.argv.pop(1)
    if command == "starts":
        starts()
    else:
        robot = activate()
        if command in ("dance", "walk"):
            from . import export_v2

            export_v2.RUN = RUN
            if command == "walk":
                export_v2.walk(robot)
            else:
                export_v2.dance()
        else:
            runpy.run_module(command, run_name="__main__", alter_sys=True)
