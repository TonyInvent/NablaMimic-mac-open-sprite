"""Bash entry point for simulation, recorded target parity and a shadow policy stream."""

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
from .core import Controller, Models, Pad, Feedback, HZ


def replay(folder, models):
    from .scenario import scripted

    ctrl = Controller(models)
    with np.load(folder / "replay.npz", allow_pickle=False) as data:
        z = dict(data)
    elapsed = []
    err = []
    if len(z["target"]) != 3500:
        raise ValueError("Truncated validation trajectory")
    for i in range(len(z["target"])):
        r = z["flags"][i]
        s = Feedback(
            z["qpos"][i, 7:],
            z["qvel"][i, 6:],
            z["qvel"][i, 3:6],
            z["root"][i],
            z["waist"][i],
            *map(bool, r[:3]),
            *r[3:],
        )
        begin = time.perf_counter_ns()
        target = ctrl.step(i / HZ, s, scripted(i), z["applied"][i])
        elapsed.append((time.perf_counter_ns() - begin) / 1e6)
        if ctrl.mode != z["mode"][i] or ctrl.frame != z["frame"][i]:
            raise ValueError(f"State mismatch at {i}")
        err.append(float(np.max(abs(target - z["target"][i]))))
    print(
        json.dumps(
            dict(
                mode="offline",
                ticks=len(err),
                max_target_error_rad=max(err),
                policy_ms_p50_p99_max=np.percentile(elapsed, [50, 99, 100]).tolist(),
                policy_over_20ms=sum(t > 20 for t in elapsed),
                motor_io=False,
            )
        )
    )
    if max(err) > 0.005 or ctrl.mode != "VELOCITY" or ctrl.frame != 960:
        raise ValueError("Replay failed")


def shadow(models, gamepad):
    # One observation per input record from a separate state estimator. No CAN socket.
    ctrl = Controller(models)
    for seq, line in enumerate(sys.stdin):
        record = json.loads(line)
        if record["seq"] != seq or record["healthy"] is not True:
            raise ValueError("Bad feedback sequence or status")
        for k in ("supine", "upright", "stationary"):
            if type(record[k]) is not bool:
                raise ValueError(k)
        s = Feedback(
            *(np.asarray(record[k], float) for k in ("q", "dq", "gyro", "root", "waist")),
            record["supine"],
            record["upright"],
            record["stationary"],
            record["hip_heel"],
            record["hip_elbow"],
        )
        pad = gamepad() if gamepad else Pad(**record["pad"])
        target = ctrl.step(record["time"], s, pad, np.asarray(record["applied"], float))
        print(
            json.dumps(
                dict(seq=seq, mode=ctrl.mode, frame=ctrl.frame, preview_target=target.tolist()),
                allow_nan=False,
            ),
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("mode", choices=("replay", "sim", "endurance", "xbox", "shadow", "shadow-xbox"))
    ap.add_argument("--device", default="/dev/input/js0")
    ap.add_argument("--record", type=Path)
    args = ap.parse_args()
    models = Models(args.folder)
    if args.mode == "replay":
        return replay(args.folder, models)
    gamepad = None
    if args.mode.endswith("xbox"):
        from .xbox import Xbox

        gamepad = Xbox(args.device)
        if not gamepad().connected:
            gamepad.close()
            raise RuntimeError("No initialized Xbox on " + args.device)
    try:
        if args.mode.startswith("shadow"):
            return shadow(models, gamepad)
        from .simulation import Scene, run

        if gamepad and args.record:
            ap.error("Recording requires a finite simulation")
        from .scenario import scripted, endurance

        long_run = args.mode == "endurance"
        result = run(
            Scene(args.folder),
            models,
            pad_source=gamepad,
            limit=None if gamepad else (18900 if long_run else 3500),
            sequence=endurance if long_run else scripted,
            save=args.record,
        )
        print(json.dumps(result))
        from .verify import check

        passed = (
            check(result)
            if not long_run
            else (
                result["dance"] == 1920
                and result["events"][-3:] == [(16900, "DANCE"), (17860, "TRANSFER"), (17970, "VELOCITY")]
                and result["late"] > 0.15
                and result["stable"] >= 20
            )
        )
        if not passed or result["peak"] > 1 or result["depth"] > 0:
            raise RuntimeError("Simulation failed")
    finally:
        if gamepad:
            gamepad.close()


if __name__ == "__main__":
    main()
