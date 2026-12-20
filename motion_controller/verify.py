"""Paired repeatable simulation checks, without opening devices."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from .simulation import Scene, run
from .core import Models


def init(folder):
    global scene, models
    scene = Scene(folder)
    models = Models(folder)


def check(r):
    return (
        r["dance"] == 960
        and r["events"][3:] == [(1650, "DANCE"), (2610, "TRANSFER"), (2720, "VELOCITY")]
        and [m for t, m in r["events"][:3]] == ["RISE", "TRANSFER", "VELOCITY"]
        and r["after"] > 0.15
        and r["forward"] > 0.15
        and r["stable"] >= 20
    )


def trial(i):
    delay, friction = [(0, 1.0), (2, 0.90), (4, 1.12)][i % 3]
    try:
        r = run(scene, models, index=i, delay=delay, friction=friction)
        r.update(completed=check(r), delay_ms=delay * 2, friction=friction)
        return r
    except Exception as e:
        return dict(index=i, completed=False, error=str(e), delay_ms=delay * 2, friction=friction)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--count", type=int, default=120)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if not 0 < args.count <= 120:
        ap.error("Choose 1 to 120 samples")
    failures = 0
    with (
        ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.folder,)) as pool,
        args.output.open("x") as out,
    ):
        for r in pool.map(trial, range(args.count)):
            print(json.dumps(r), file=out, flush=True)
            if not r["completed"] or r["peak"] > 1 or r["depth"] > 0:
                print(r, flush=True)
                failures += 1
    print(f"{args.count-failures} / {args.count} passed")
    if failures:
        raise SystemExit(1)
