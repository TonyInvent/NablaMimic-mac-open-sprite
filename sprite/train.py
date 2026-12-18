"""Train the OpenSprite task with the upstream NablaPO training loop."""
import argparse
import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path

from nablapo.config import resolve, write_record
from nablapo.core import checkpoint
from nablapo.core.trainer import Trainer
from .assets import BANKS
from .task import SpriteTask


@contextmanager
def retain_full_checkpoints(out):
    """Keep a hard link before the upstream trainer rotates its resume file."""
    save = checkpoint.save
    archive = out/"full_archive"
    archive.mkdir(exist_ok=True)

    def save_and_link(path, trees, meta):
        save(path, trees, meta)
        if path.name.startswith("full_"):
            (archive/path.name).hardlink_to(path)

    checkpoint.save = save_and_link
    try:
        yield
    finally:
        checkpoint.save = save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--resume", action="store_true", help="Restore the latest full checkpoint in --out")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--set", nargs="+", default=[])
    args = ap.parse_args()
    start = time.monotonic()
    resume = None
    if args.resume:
        if args.config or args.set:
            ap.error("--resume uses the saved config and takes no overrides")
        resume = checkpoint.latest(args.out / "ckpt")
        if resume is None or (args.out / "DONE").exists():
            ap.error("Expected an unfinished run with a full checkpoint")
        res = resolve(args.out / "config.resolved.toml")
        record = json.loads((args.out / "run.jsonl").read_text().splitlines()[0])
        digest = hashlib.sha256(BANKS[res.config.task.data_dir].read_bytes()).hexdigest()
        if digest != record["task"]["data_sha256"]:
            ap.error("The motion bank changed since training started")
    else:
        res = resolve(args.config or "configs/pocket.toml", args.set)
    if res.config.task.data_dir not in BANKS:
        ap.error(f"Unknown motion bank, expected one of {list(BANKS)}")
    if res.config.task.data_dir == "lafan40":
        path = BANKS["lafan40"]
        qa = json.loads(path.with_name("quality.json").read_text())
        if (qa["clips"] != 40 or qa["frames"] != 441120 or
                qa["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()):
            ap.error("Incomplete or changed LAFAN1 motion bank")
    if res.config.eval.every or res.config.wm.mode != "off":
        ap.error("Use direct physics gradients and the separate sprite.evaluate command")
    if not resume:
        args.out.mkdir(parents=True)
        write_record(res, args.out)
    trainer = Trainer(res.config, SpriteTask(res.config.task), args.out, resume=resume)
    if res.config.task.data_dir == "lafan40":
        with retain_full_checkpoints(args.out):
            trainer.run()
    else:
        trainer.run()
    if not (args.out / "DONE").exists():
        raise SystemExit("Training stopped before completion. Check HALTED or DIVERGED.")
    print("Total training seconds", time.monotonic()-start)


if __name__ == "__main__":
    main()
