"""Compare transitions at identical live states and exercise a virtual remote in MuJoCo."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

import numpy as np

from .handoff import READY_DEADLINE, DEFAULT_VELOCITY, HandoffSimulator, Pad
from .rise import FPS, sample_starts

TICKS = 1050
LEVELS = ("nominal", "stress", "extended")


def scenario():
    for i in range(TICKS):
        if i < 170:
            # A held trigger and a previous request must not arm the next actor.
            yield Pad(i, True, (0.4, 0, 0))
        elif 200 <= i < 490:
            yield Pad(i, True, (0.4 if i >= 220 else 0, 0, 0))
        elif 680 <= i < 830:
            yield Pad(i, True, (0, 0, 0.4 if i >= 700 else 0))
        elif 830 <= i < 1000:
            yield None
        elif i >= 1000:
            yield Pad(i, True, (0.4, 0, 0))
        else:
            yield Pad(i)


def measure(trace):
    measured = trace["measured"]

    def mean(a, b):
        return measured[a:b].mean(axis=0)

    vx = float(mean(440, 490)[0])
    turn = float(mean(780, 830)[2])
    release = float(np.linalg.norm(mean(630, 680)[:2]))
    stop = mean(1000, TICKS)
    quiet = not (
        trace["enabled"][:200].any()
        or trace["enabled"][830:].any()
        or trace["cmd"][:220].any()
        or trace["cmd"][630:680].any()
        or trace["cmd"][940:].any()
    )
    passed = (
        quiet
        and vx > 0.2
        and turn > 0.1
        and release < 0.08
        and np.linalg.norm(stop[:2]) < 0.08
        and abs(stop[2]) < 0.08
    )
    return dict(
        vx=vx,
        yaw=turn,
        release_speed=release,
        final_speed=float(np.linalg.norm(stop[:2])),
        final_yaw=float(stop[2]),
        quiet=quiet,
        tracking=bool(passed),
    )


def init(onnx, velocity):
    global sim
    sim = HandoffSimulator(onnx, velocity)


def trial(job):
    i, seed, q, out = job
    level = LEVELS[i % 3]
    noise = None if level == "nominal" else seed * 10000 + i
    extended = level == "extended"
    r = sim.stand(q, noise, extended, save=out / "rise.npz" if out else None)
    row = dict(
        sample=i,
        group=level,
        stand=r["success"],
        admitted=sim.live is not None,
        up=r["up"],
        delay_ms=r["delay_ms"],
        friction=r["friction"],
        rise_speed=max(r["speed"], r.get("post", {}).get("speed", 0)),
        rise_overlap_mm=max(r["mm"], r.get("post", {}).get("mm", 0)),
    )
    if sim.live is None:
        return row
    # Branch for the controls only. The main trial uses the original live MjData.
    end = sim.live.time
    for mode in ("pose", "direct", "target2", "target"):
        main = mode == "target"
        d = sim.live if main else copy(sim.live)
        req = scenario() if main else (Pad(t) for t in range(READY_DEADLINE + 1))
        result, trace = sim.transfer(d, r, req, mode, noise, extended)
        assert np.isclose(d.time, end + result["ticks"] * 0.02)
        row.update({mode + "_" + k: v for k, v in result.items()})
        if main:
            if result["ticks"] == TICKS:
                row.update(measure(trace))
            if out:
                np.savez_compressed(out / "remote.npz", **trace)
    return row


def summary(rows):
    def quantile(field):
        vals = [r[field] for r in rows if field in r]
        if vals:
            return np.percentile(vals, [0, 50, 95, 100]).round(6).tolist()

    result = dict(
        n=len(rows),
        stood=sum(r["stand"] for r in rows),
        admitted=sum(r["admitted"] for r in rows),
        tracked=sum(r.get("tracking", False) for r in rows),
        rise_contacts=sum(bool(r["rise_overlap_mm"] > 0) for r in rows),
        rise_fast=sum(bool(r["rise_speed"] > 1) for r in rows),
        remote_contacts=sum(r.get("target_overlap_mm", 0) > 0 for r in rows),
        remote_fast=sum(r.get("target_speed_ratio", 0) > 1 for r in rows),
    )
    for mode in ("pose", "direct", "target2", "target"):
        result[mode + "_ready"] = sum(r.get(mode + "_ready", False) for r in rows)
        result[mode + "_step_deg"] = quantile(mode + "_peak_step_deg")
    for key in (
        "vx",
        "yaw",
        "release_speed",
        "final_speed",
        "final_yaw",
        "target_torque_nm",
        "target_speed_ratio",
    ):
        result[key] = quantile(key)
    return result


def endurance(sim, folder):
    """Repeat sample zero and request motion again after 330 seconds on the velocity actor."""
    q = np.load(folder / "starts.npy")[0]
    rise = sim.stand(q)
    start = 330 * FPS
    end = start + 600

    def stream():
        yield from scenario()
        for i in range(TICKS, end):
            if i < start:
                yield None
            elif start + 20 <= i < start + 320:
                yield Pad(i, True, (0.4 if i >= start + 40 else 0, 0, 0))
            else:
                yield Pad(i)

    result, t = sim.transfer(sim.live, rise, stream())
    assert result["ticks"] == end and result["status"] == "complete"
    assert not t["cmd"][TICKS : start + 40].any()
    assert np.isclose(sim.live.time, (end + rise["up"] + rise["stayed"]) / FPS)
    with np.load(folder / "remote.npz") as original:
        for key in original.files:
            np.testing.assert_array_equal(original[key], t[key][:TICKS])
    result.update(
        total_time=sim.live.time,
        velocity_s=end / FPS,
        second_request_s=(start + 40) / FPS,
        second_vx=float(t["measured"][start + 270 : start + 320, 0].mean()),
        final_velocity=t["measured"][-50:].mean(axis=0).tolist(),
        min_pelvis_z=float(t["q"][:, 2].min()),
    )
    assert result["second_vx"] > 0.2 and np.linalg.norm(result["final_velocity"]) < 0.08
    np.savez_compressed(folder / "long_session.npz", **t)
    (folder / "long_session.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--velocity", type=Path, default=DEFAULT_VELOCITY)
    parser.add_argument("--seed", type=int, default=953100)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--endurance", action="store_true", help="Also test a late command after 330 s")
    args = parser.parse_args()
    if not 1 <= args.count <= 10000:
        parser.error("Use 1 to 10000 starts")
    args.out.mkdir(parents=True, exist_ok=False)
    source = HandoffSimulator(args.onnx, args.velocity)
    poses, rejected = sample_starts(source, args.seed, args.count)
    np.save(args.out / "starts.npy", poses)
    meta = dict(
        seed=args.seed,
        count=args.count,
        rejected=rejected,
        velocity=source.velocity.digest,
        rise=json.loads((args.onnx / "contract.json").read_text())["onnx"]["sha256"],
        percentiles=[0, 50, 95, 100],
        demo=0,
    )
    (args.out / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
    jobs = [(i, args.seed, q, args.out if i == 0 else None) for i, q in enumerate(poses)]
    rows = []
    with ProcessPoolExecutor(
        args.workers, initializer=init, initargs=(args.onnx, args.velocity)
    ) as pool:
        for row in pool.map(trial, jobs):
            rows.append(row)
            if len(rows) % 30 == 0 or len(rows) == args.count:
                print(len(rows), summary(rows)["tracked"], flush=True)
    with (args.out / "results.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    groups = {level: summary([r for r in rows if r["group"] == level]) for level in LEVELS}
    groups["all"] = summary(rows)
    (args.out / "summary.json").write_text(
        json.dumps(groups, indent=2, default=lambda v: v.item(), allow_nan=False) + "\n"
    )
    print(groups["all"])
    if args.endurance:
        print(endurance(source, args.out))


if __name__ == "__main__":
    main()
