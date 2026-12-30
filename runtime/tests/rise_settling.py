"""Device-free checks of live rise settling using Vpxcfsmi and MuJoCo."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rise_session as rs
from bridge import require
from foot_clearance_replay import read_trace


def recorded(cfg, trace, original=False):
    from motion_controller.core import Pad
    x, sent = read_trace(trace, cfg)
    require(len(x) == 598 and np.isnan(sent[-1]).all(), "Expected Vpxcfsmi through tick 597")
    with rs.Native(cfg) as ctrl, rs.XSomaCheck(cfg) as pd:
        actor = rs.Rise(cfg, ctrl, pd)
        raw = hashlib.sha256()
        report = dict(recorded=len(x), hardware_io=False)
        for i, sensor in enumerate(x):
            try:
                mode, still, target = actor.evaluate(i, sensor)
            except RuntimeError as exc:
                if not original or i != 597 or str(exc) != "Unstable stand":
                    raise
                return dict(report, stopped=i, raw_sha256=raw.hexdigest())
            require(rs.MODES[mode] == "RISE" and not actor.result.armed
                    and not any(actor.result.command), "Unexpected handoff during recording")
            if i < len(x)-1:
                require(np.array_equal(target, sent[i]), f"Target mismatch at {i}")
                raw.update(np.array(actor.result.raw).tobytes())
        require(not original, "Original stop was not reproduced")
        report.update(raw_sha256=raw.hexdigest(), exact_targets=len(x)-1)

        # The recording ends at the old deadline. Repeat measured states
        # to test the state machine separately from physical settling.
        held = Pad((.5, 0., 0.), lt=True, a=True)
        quiet, moving = x[-1], x[576]
        tick = len(x)

        def step(sensor, expected, pad=held):
            nonlocal tick
            mode, _, _ = actor.evaluate(tick, sensor, pad)
            require(rs.MODES[mode] == expected, f"Unexpected phase at {tick}")
            tick += 1
            return actor.result

        def disarmed(sensor, phase, count):
            for _ in range(count):
                result = step(sensor, phase)
                require(not result.armed and not any(result.command), "Accepted held controls")

        disarmed(quiet, "RISE", 5)  # 14 real samples plus five is still too short.
        disarmed(moving, "RISE", 60)
        disarmed(quiet, "RISE", 19)
        disarmed(quiet, "TRANSFER", 1)
        disarmed(moving, "TRANSFER", 300)
        disarmed(quiet, "TRANSFER", 19)
        disarmed(quiet, "VELOCITY", 1)
        require(not step(quiet, "VELOCITY", Pad(lt=True)).armed, "Stale LT")
        step(quiet, "VELOCITY", Pad())
        require(step(quiet, "VELOCITY", Pad(lt=True)).armed, "Fresh LT rejected")
        require(step(quiet, "VELOCITY", Pad((.4,0.,0.),lt=True)).command[0]>0, "No walk")
        return dict(report, synthetic_events=actor.events, fresh_rearm=True)


def simulation(cfg, capture, timing_run, scenario):
    from motion_controller.simulation import Scene, mj
    sensor = rs.baseline(cfg, capture)
    q = cfg.kin.joints(sensor[:31])
    start = rs.rise_loop.reconstruct(Scene(cfg.bundle), q, rs.body_rotation(sensor[62:])).qpos.copy()
    schedules, _ = rs.handoff_schedules_ns(timing_run, cfg.rise_ticks)
    original = Scene.feedback
    tick = -1
    up = transfer = None
    streak = 0
    injected = None
    estimator = rs.ModelFeedback(cfg) if scenario == "estimator" else None

    def feedback(scene, data, initial):
        nonlocal tick, up, streak, injected
        if estimator is not None and scene is estimator.scene:
            return original(scene, data, initial)
        tick += 1
        if ((scenario == "lost-rise" and up is not None and tick == up+260) or
                (scenario == "lost-transfer" and transfer is not None and tick == transfer+260)):
            # Remove the ground contact in the test scene only.
            data.qpos[2] += .08
            mj.mj_forward(scene.m, data)
            injected = tick
        state = original(scene, data, initial)
        if injected == tick:
            require(not state.upright, "Support fault did not reach scene")
        if estimator is not None:
            flags = estimator.estimate(rs.rise_loop.feedback(cfg, data), initial)
            for key in ("supine", "upright", "stationary", "hip_heel", "hip_elbow"):
                setattr(state, key, flags[key])
        streak = streak+1 if tick>50 and state.upright else 0
        if streak == 50 and up is None:
            up = tick
        if scenario != "estimator" and up is not None:
            # Delay only the stationarity signal. Physics and control remain closed-loop.
            if tick < up+270 or (transfer is not None and tick < transfer+270):
                state.stationary = False
        return state

    class Observer(rs.Native):
        def step(self, sample):
            nonlocal transfer
            result = super().step(sample)
            require(not result.armed and not any(result.command), "Unexpected virtual movement")
            if transfer is None and rs.MODES[int(result.mode)] == "TRANSFER":
                transfer = tick
            return result

    with patch.object(Scene, "feedback", feedback), patch.object(rs.rise_loop, "Native", Observer):
        result = rs.rise_loop.run(cfg, start, 0, transport=True, wrist_stop_10ms=True,
                                  delays_ns=schedules["last_receipt"])
    return dict(scenario=scenario, up=up, transfer=transfer, injected=injected,
                **{k:result[k] for k in ("events","reason","passed","time_s","final_stationary_ticks")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release")
    parser.add_argument("incident", type=Path)
    parser.add_argument("scenario", choices=("original","recorded","delayed","lost-rise",
                                             "lost-transfer","estimator"))
    args = parser.parse_args()
    config = rs.Config(args.release)
    if args.scenario in ("original","recorded"):
        report = recorded(config, args.incident/"active/supervisor.csv", args.scenario=="original")
    else:
        inputs = rs.read(args.incident/"start-check.json")
        report = simulation(config, Path(inputs["capture"]), Path(inputs["qualification"]), args.scenario)
    print(json.dumps(report), flush=True)
    faults = {"lost-rise":"Lost standing support", "lost-transfer":"Lost standing support after rise"}
    if args.scenario in faults:
        require(report["injected"] is not None and not report["passed"]
                and report["reason"] == faults[args.scenario]
                and round(report["time_s"]*50) == report["injected"], "Support fault missed")
    elif args.scenario in ("delayed","estimator"):
        require(report["passed"], "Closed-loop handoff failed")
        if args.scenario == "delayed":
            require(report["transfer"] >= report["up"]+289 and
                    report["events"][-1][0] >= report["transfer"]+289, "Early handoff")
