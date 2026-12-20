"""Run disjoint placement batches and persist enough detail to replay every exception."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from dataclasses import asdict
import argparse
import csv
import hashlib
import json
import time

import numpy as np

from .rise import Simulator, TUNED, sample_starts


def initialize(export):
    global sim
    sim = Simulator(export)


def evaluate(item):
    i, start, seed, level, folder = item
    stress = None if level == "nominal" else seed * 10000 + i
    opts = dict(stress=stress, challenge=level == "extended")
    row = sim.run(start, **opts)
    parts = [row, row.get("post", {})]

    def peak(key):
        return max(p.get(key, 0.0) for p in parts)

    flagged = not row["success"] or peak("mm") > 0 or peak("speed") > 1
    if flagged:
        # Repeat with a trace only when needed. Keep one measurement in the denominator.
        trace = folder / f"{level}-{seed}-{i}.npz"
        replay = sim.run(start, save=trace, **opts)
        if any(row[k] != replay[k] for k in ["up", "done", "success", "speed", "mm"]):
            raise RuntimeError("Non-deterministic replay")
    return dict(
        group=level,
        seed=seed,
        sample=i,
        success=row["success"],
        up_s=row["up"] / 50,
        hold_s=row["stayed"] / 50,
        dance_s=row["done"] / 50,
        overlap_mm=peak("mm"),
        speed_ratio=peak("speed"),
        torque_nm=peak("torque"),
        head_n=peak("head"),
        max_angle_deg=row["peak_joint_excess_deg"],
        joint=row["peak_joint"],
        wrist_deg=peak("wrist_excess_deg"),
        rise_wrist_ms=row["wrist_any_ms"],
        rise_wrist_gt_1_ms=row["wrist_time_ms"],
        rise_sat_pct=row["sat"],
        rise_waist_long_ms=row["waist_long_ms"],
        rise_waist_rms_nm=row["waist_rms"],
        rise_wrist_sat_pct=row["wrist_sat_pct"],
        mae_deg=row.get("mae"),
        delay_ms=row["delay_ms"],
        friction=row["friction"],
        bias_deg=row["sensor_bias_deg"],
        flagged=flagged,
    )


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.item()) + "\n")
    tmp.replace(path)


def summarize(folder):
    batches = [json.loads(f.read_text()) for f in sorted(folder.glob("batch-*.json"))]
    rows = [r for b in batches for r in b["rows"]]
    report = {}
    for group in sorted({r["group"] for r in rows}):
        batch = [r for r in rows if r["group"] == group]
        metrics = dict(
            n=len(batch),
            completed=sum(r["success"] for r in batch),
            overlap=sum(r["overlap_mm"] > 0 for r in batch),
            overspeed=sum(r["speed_ratio"] > 1 for r in batch),
            exceptions=sum(r["flagged"] for r in batch),
        )
        for key in [
            "up_s",
            "wrist_deg",
            "rise_wrist_ms",
            "rise_wrist_gt_1_ms",
            "rise_sat_pct",
            "rise_waist_long_ms",
            "rise_wrist_sat_pct",
            "max_angle_deg",
            "head_n",
            "speed_ratio",
            "torque_nm",
        ]:
            vals = [r[key] for r in batch]
            metrics[key] = dict(
                zip(["median", "p95", "max"], np.percentile(vals, [50, 95, 100]).round(5).tolist())
            )
        report[group] = metrics
    if rows:
        tmp = folder / "results.csv.tmp"
        with tmp.open("w") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(folder / "results.csv")
    write_json(folder / "summary.json", report)
    return report


def run(args):
    dest = args.out
    dest.mkdir(exist_ok=True, parents=True)
    source = Simulator(args.onnx)
    contract = json.loads((args.onnx / "contract.json").read_text())
    meta = dict(
        controller=asdict(TUNED),
        export=contract["onnx"]["sha256"],
        source=hashlib.sha256(Path(__file__).with_name("rise.py").read_bytes()).hexdigest(),
        seed=args.seed,
        levels=args.levels,
        size=args.size,
    )
    config = dest / "config.json"
    if config.exists() and json.loads(config.read_text()) != meta:
        raise ValueError("Choose a new output directory for a changed study")
    write_json(config, meta)
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(args.onnx,)) as pool:
        for j in range(args.batches):
            if args.until and time.time() >= args.until:
                break
            seed = args.seed + j
            path = dest / f"batch-{seed}.json"
            if path.exists():
                continue
            level = args.levels[j % len(args.levels)]
            starts, rejected = sample_starts(source, seed, args.size)
            np.save(dest / f"starts-{seed}.npy", starts)
            items = [(i, q, seed, level, dest) for i, q in enumerate(starts)]
            rows = list(pool.map(evaluate, items))
            write_json(path, dict(seed=seed, level=level, rejected=rejected, rows=rows))
            status = summarize(dest)[level]
            print(seed, level, status["completed"], status["n"], status["exceptions"], flush=True)
    summarize(dest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("onnx", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=962000)
    ap.add_argument("--size", type=int, default=100)
    ap.add_argument("--batches", type=int, default=3)
    ap.add_argument(
        "--levels",
        nargs="+",
        choices=["nominal", "stress", "extended"],
        default=["nominal", "stress", "extended"],
    )
    ap.add_argument("--until", type=float, help="Stop launching new batches at this Unix time")
    run(ap.parse_args())
