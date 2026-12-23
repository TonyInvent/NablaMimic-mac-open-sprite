"""Export a v2 EMA checkpoint for controller tests using all 40 reference clips."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
from nablapo.config import resolve
from nablapo.core.trainer import actor_spec_for
from nablapo.nets import actor

from .v2 import activate, ROOT


def main(update):
    activate()
    from .assets import BANKS
    from .evaluate import export
    from .export import export as onnx_export
    from .task import SpriteTask

    run = ROOT / "runs/v2/lafan40"
    cfg = resolve(run / "config.resolved.toml").config
    record = json.loads((run / "run.jsonl").read_text().splitlines()[0])["task"]
    if (record["clips"], record["frames"]) != (40, 441120):
        raise ValueError("Full reference bank required")
    if record["data_sha256"] != hashlib.sha256(BANKS[cfg.task.data_dir].read_bytes()).hexdigest():
        raise ValueError("Reference bank changed")
    out = run / f"eval_{update:06d}"
    if (out / "onnx").exists():
        raise FileExistsError(out / "onnx")
    env = SpriteTask(cfg.task).make_env(eval_mode=True)
    template = actor.init(jax.random.PRNGKey(0), actor_spec_for(env, cfg))
    export(run, out, template, update)
    del env
    onnx_export(out, out / "onnx")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("update", type=int)
    main(ap.parse_args().update)
