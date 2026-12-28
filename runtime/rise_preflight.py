"""Audit the recorded rise with an optional read-only physical Xbox. Never open CAN."""
import argparse
import json
import sys
from pathlib import Path
import time

import numpy as np

from bridge import Config, Native, require
from replay import limits, packet, recordings, stats


def excursions(x, low, high, names):
    excess = np.maximum(low - x, x - high)
    counts = (excess > 0).sum(axis=1)
    return dict(
        outside=int(np.count_nonzero(counts)),
        indices=np.flatnonzero(counts).tolist(),
        axes={name: dict(poses=int((v > 0).sum()), max_rad=float(v.max()))
              for name, v in zip(names, excess.T) if v.max() > 0},
    )


def starts(cfg):
    q = np.load(cfg.bundle / "starts.npy", allow_pickle=False)[:, 7:]
    require(q.shape == (120, 31) and np.isfinite(q).all(), "Unexpected start poses")
    m = cfg.kin.motors(q)
    return dict(poses=len(q), joint=excursions(q, cfg.low, cfg.high, cfg.joints),
                motor_soft=excursions(m, cfg.motor_low, cfg.motor_high, cfg.motors),
                motor_hard=excursions(m, cfg.hard_low, cfg.hard_high, cfg.motors))


def faults(cfg, z):
    # Exercise the policy clock independently from any physical input.
    results = {}
    for name, message in (("non_supine", "Supine placement"), ("stop", "operator stop"),
                          ("late_feedback", "clock violation"), ("lost_support", "Lost standing support"),
                          ("rise_timeout", "Rise timeout")):
        with Native(cfg) as ctrl:
            for i in range(cfg.rise_ticks+1):
                s = packet(z, i)
                if name == "non_supine":
                    s.supine = 0
                elif name == "stop" and i == 10:
                    s.stop = 1
                elif name == "late_feedback" and i == 10:
                    s.stamp += .001
                elif name == "lost_support" and i == 350:
                    s.upright = 0
                elif name == "rise_timeout":
                    s.upright = s.stationary = 0
                try:
                    ctrl.step(s)
                except RuntimeError as exc:
                    if name=="rise_timeout":
                        require(i==cfg.rise_ticks,"Early rise timeout")
                    require(message in str(exc), f"Unexpected {name} fault at {i}: {exc}")
                    try:
                        ctrl.step(packet(z, 0))
                    except RuntimeError as latched:
                        require("latched" in str(latched), "Fault did not latch")
                        results[name] = dict(tick=i, latched=True, reason=str(exc))
                    break
            require(name in results, f"Missed injected fault {name}")
    return results


def neutral(xbox, pad):
    return (not pad.lt and not pad.a and not any(xbox.buttons[k] for k in xbox.ids)
            and max(map(abs, pad.axes)) <= .12 and xbox.axes[5] < .60)


def wait_for_xbox(xbox, samples=100, timeout=30.):
    """Preflight only. Runtime sampling must never wait or ignore lost input."""
    start = time.monotonic()
    axes = []
    prompted = False
    while True:
        pad = xbox()
        require(not pad.stop, "Xbox stop requested")
        if xbox.pending_axes:
            ready = False
        else:
            require(pad.connected, "Xbox disconnected or input incomplete")
            ready = neutral(xbox, pad)
        if ready:
            axes.append(pad.axes)
            if len(axes) == samples:
                return np.asarray(axes)
        else:
            axes.clear()
            if not prompted:
                if xbox.pending_axes:
                    print("Waiting for fresh Xbox stick input. Move both sticks once, then release.",
                          file=sys.stderr, flush=True)
                else:
                    print("Waiting for Xbox neutral. Center sticks and release LT, A, LB and RB.",
                          file=sys.stderr, flush=True)
                prompted = True
        if time.monotonic()-start >= timeout:
            if xbox.pending_axes:
                raise ValueError(f"Xbox missing fresh stick events on axes {sorted(xbox.pending_axes)}")
            raise ValueError(f"Xbox failed to stay neutral, last axes {pad.axes}, LT {xbox.axes[5]}")
        time.sleep(.02)


def read_neutral(xbox):
    pad = xbox()
    require(pad.connected and not pad.stop, "Xbox unavailable or stop requested")
    require(neutral(xbox,pad), "Xbox not neutral")
    return pad


def audit(cfg, xbox=None):
    z = recordings(cfg)
    ticks = np.flatnonzero(z["mode"] == "RISE")
    require(np.array_equal(ticks, np.arange(cfg.transfer_tick)), "Unexpected rise segment")
    z = {k: v[:len(ticks)] for k, v in z.items()}
    outputs, elapsed, scheduled, pads = [], [], [], []
    with Native(cfg) as ctrl:
        if xbox:
            wait_for_xbox(xbox)
        start = time.monotonic_ns()
        for i in range(len(ticks)):
            due = start + 20_000_000*i
            if xbox:
                time.sleep(max(0, due-time.monotonic_ns())/1e9)
            begin = time.monotonic_ns()
            pad = read_neutral(xbox) if xbox else None
            out = ctrl.step(packet(z, i, pad))
            end = time.monotonic_ns()
            require(out.mode == 0 and out.frame == 0, f"Unexpected mode at {i}")
            elapsed.append((end-begin)/1e6)
            if xbox:
                scheduled.append((end-due)/1e6)
                pads.append(pad.axes)
            outputs.append(out)
    targets = np.array([np.asarray(out.target) for out in outputs])
    error = float(np.max(abs(targets-z["target"])))
    report = dict(
        scope="recorded_rise_only", motor_io=False, can_opened=False,
        hardware_qualification="not_run", drive_disable_readbacks=None,
        ticks=len(outputs), max_target_error_rad=error, parity_pass=error <= .005,
        policy_ms=stats([o.policy_ms for o in outputs]), step_ms=stats(elapsed),
        xbox=None, rise_limits=limits(cfg, z, outputs), starts=starts(cfg),
    )
    if xbox:
        report["xbox"] = dict(device=xbox.path, neutral_samples=len(pads),
                              max_abs_axes=np.max(np.abs(pads), axis=0).tolist(),
                              button_indices=dict(zip(("A", "LB", "RB"), xbox.ids)),
                              scheduled_to_finish_ms=stats(scheduled))
    report["reference_limits_pass"] = not any(r["ticks"] for r in report["rise_limits"].values())
    report["injected_policy_faults"] = faults(cfg, z)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release")
    parser.add_argument("--xbox", choices=["/dev/input/js0"])
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    config = Config(args.release)
    joystick = None
    if args.xbox:
        from xbox import Xbox
        joystick = Xbox(args.xbox)
    try:
        result = audit(config, joystick)
    finally:
        if joystick:
            joystick.close()
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("starts", "rise_limits")}))
    print("Reference limit violations by tick", {k: v["ticks"] for k, v in result["rise_limits"].items()})
    print("Start poses outside bounds", {k: result["starts"][k]["outside"] for k in ("joint","motor_soft","motor_hard")})
    if not result["parity_pass"] or result["step_ms"]["over_20ms"] or (
            joystick and result["xbox"]["scheduled_to_finish_ms"]["over_20ms"]):
        raise SystemExit(1)
    if not result["reference_limits_pass"] or any(
            result["starts"][k]["outside"] for k in ("joint","motor_soft","motor_hard")):
        raise SystemExit(2)
