"""Offline regression for the Landing Phase post-dance stop in Ic2VdqgO."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rise_session as rs
from foot_clearance_replay import read_trace
from replay import recordings
from bridge import require


def run(cfg, trace, rise, expected, out):
    from motion_controller.core import Pad
    from motion_controller.scenario import scripted
    with trace.open() as f:
        rows = list(csv.DictReader(f))
    require([int(r["sample"]) for r in rows[-212:]] == list(range(4553, 4765)),
            "Missing dance anchor or transfer feedback")
    require(int(rows[-212]["dance_frame"]) == 960, "Wrong dance boundary")
    keys = [motor + unit for unit in ("_rad", "_rad_s") for motor in cfg.motors]
    keys += "gyro_x gyro_y gyro_z qw qx qy qz".split()
    targets = [j + "_requested_rad" for j in cfg.joints]
    sensor = np.array([[float(r[k]) for k in keys] for r in rows[-211:]])
    sent = np.array([[float(r[k]) for k in targets] for r in rows[-212:-1]])
    require(not any(rows[-1][k] for k in targets), "Unexpected target at stop")
    measured, _ = read_trace(rise, cfg)
    release = recordings(cfg)
    outputs, raw, obs, flags = [], [], [], []
    with rs.Native(cfg) as ctrl, rs.XSomaCheck(cfg) as pd:
        actor = rs.Rise(cfg, ctrl, pd)
        # The robot retains only 1000 samples. Drive the supervisor through
        # a known prelude, then substitute the actual last applied target.
        # The native transfer resets the entire walking history at that tick.
        for i in range(2610):
            actor.evaluate(i, measured[i] if i < 700 else release["sensor"][i], scripted(i))
        require(actor.result.frame == 960 and actor.events[-1][1] == "DANCE", "Wrong prelude")
        actor.last = sent[0].copy()
        for j, (x, r) in enumerate(zip(sensor, rows[-211:])):
            pad = Pad(tuple(float(r[k]) for k in ("stick_forward", "stick_left", "stick_yaw")),
                      **{k: r[k] == "True" for k in ("lt", "a", "connected", "stop")})
            try:
                mode, still, target = actor.evaluate(2610+j, x, pad)
            except RuntimeError as e:
                if expected != "original" or j != 210 or str(e) != "Unstable transition":
                    raise
                break
            require(rs.MODES[mode] == "TRANSFER" and not actor.result.armed
                    and not any(actor.result.command), "Accepted motion while settling")
            flags.append(still)
            outputs.append(target)
            raw.append(list(actor.result.raw))
            obs.append(list(actor.result.observation)[:993])
        require(len(outputs) == (210 if expected == "original" else 211), "Unexpected stop")
        err = float(np.max(np.abs(np.array(outputs[:210])-sent[1:])))
        require(err < 1e-6, f"Recorded target mismatch {err}")
        report = dict(run=trace.parents[1].name, variant=expected, recorded_ticks=len(sensor),
                      emitted_ticks=len(outputs), max_target_diff_rad=err,
                      raw_hash=hashlib.sha256(np.array(raw[:210]).tobytes()).hexdigest(),
                      recorded_end=actor.events[-1][1], stationary_ticks=sum(flags))
        if expected != "original":
            # Beyond the real trace, exercise the admission boundary with
            # repeated measured inputs. This is not a closed-loop prediction.
            quiet = sensor[flags.index(True)]
            moving = sensor[flags.index(False)]
            tick = 2821

            def step(x, pad):
                nonlocal tick
                mode, _, _ = actor.evaluate(tick, x, pad)
                tick += 1
                return rs.MODES[mode], bool(actor.result.armed), tuple(actor.result.command)

            held = Pad(lt=True, a=True)
            for _ in range(150):
                require(step(moving, held) == ("TRANSFER", False, (0.,)*3), "Motion during wait")
            if expected == "support":
                # Inject loss of support while retaining a valid inertial orientation.
                estimate = actor.model.estimate
                actor.model.estimate = lambda x, initial: dict(estimate(x, initial), upright=False)
                try:
                    step(quiet, held)
                except RuntimeError as e:
                    require(str(e) == "Lost standing support after dance", str(e))
                else:
                    raise AssertionError("Lost support ignored")
                report["support_fault"] = True
            else:
                for _ in range(19):
                    require(step(quiet, held)[0] == "TRANSFER", "Early handoff")
                for _ in range(105):
                    require(step(quiet, held) == ("VELOCITY", False, (0.,)*3), "Stale pad")
                step(quiet, Pad())
                require(step(quiet, Pad(lt=True))[1], "No fresh arm")
                require(step(quiet, Pad((.5, 0., 0.), lt=True))[2][0] > 0, "No walk")
                report["synthetic_rearm"] = True
    np.savez(out.with_suffix(".npz"), obs=obs, raw=raw, sensor=sensor, targets=sent[1:],
             feedback_ns=[int(r["feedback_ns"]) for r in rows[-211:]])
    out.write_text(json.dumps(report, indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release")
    parser.add_argument("trace", type=Path)
    parser.add_argument("rise", type=Path)
    parser.add_argument("expected", choices=["original", "fixed", "support"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(rs.Config(args.release), args.trace, args.rise, args.expected, args.out)
