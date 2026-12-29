"""Replay the release through synthetic motor and P0 feedback without device access."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from bridge import Config, MODES, Native, require, sample


def recordings(cfg, yaw=0):
    from motion_controller.core import yaw as rotate
    with np.load(cfg.bundle / "replay.npz", allow_pickle=False) as npz:
        z = dict(npz)
    require(len(z["target"]) == 3500, "Incomplete replay")
    q, dq = z["qpos"][:, 7:], z["qvel"][:, 6:]
    w, x, y, a = z["qpos"][:, 3:7].T
    c, s = np.cos(yaw / 2), np.sin(yaw / 2)
    w, x, y, a = c*w-s*a, c*x-s*y, c*y+s*x, c*a+s*w
    # Compose world-from-body with the P0 mount rotation (180 degrees about X-Z).
    quat = np.stack((a-x, w-y, x+a, -w-y), axis=1) / np.sqrt(2)
    z["sensor"] = np.column_stack((*cfg.kin.motors(q, dq),
                                    -z["qvel"][:, 3:6][:, ::-1], quat))
    z["root"] = rotate(yaw) @ z["root"]
    z["waist"] = rotate(yaw) @ z["waist"]
    return z


def packet(z, i, pad=None, seq=None):
    from motion_controller.scenario import scripted
    seq = i if seq is None else seq
    return sample(z["sensor"][i], z["waist"][i], z["applied"][i], z["flags"][i],
                  scripted(i) if pad is None else pad, seq, seq/50)


def stats(ms):
    return dict(zip(("p50", "p99", "max"), np.percentile(ms, [50, 99, 100]).tolist()),
                over_20ms=int(np.count_nonzero(np.asarray(ms) > 20)))


def expected_targets(cfg, z):
    """Retain the release golden targets for rise and dance on identical feedback."""
    if not cfg.mac_walk:
        return z["target"]
    from motion_controller.core import Controller, Models, Feedback
    from motion_controller.scenario import scripted
    ref = Controller(Models(cfg.bundle))
    targets = z["target"].copy()
    for i, flags in enumerate(z["flags"]):
        state = Feedback(z["qpos"][i, 7:], z["qvel"][i, 6:], z["qvel"][i, 3:6],
                         z["root"][i], z["waist"][i], *map(bool, flags[:3]), *flags[3:])
        target = ref.step(i/50, state, scripted(i), z["applied"][i])
        require(ref.mode == z["mode"][i], f"Reference mode mismatch at {i}")
        if ref.mode in ("TRANSFER", "VELOCITY"):
            targets[i] = target
    return targets


def check_reference(cfg, z, outputs):
    from motion_controller.core import Controller, Models, Feedback
    from motion_controller.scenario import scripted
    ref = Controller(Models(cfg.bundle))
    maxima = {}
    for i, out in enumerate(outputs):
        q, dq, flags = z["qpos"][i, 7:], z["qvel"][i, 6:], z["flags"][i]
        state = Feedback(q, dq, z["qvel"][i, 3:6], z["root"][i], z["waist"][i],
                         *map(bool, flags[:3]), *flags[3:])
        target = ref.step(i/50, state, scripted(i), z["applied"][i])
        obs = ref.h.ravel()
        if ref.mode in ("TRANSFER", "VELOCITY"):
            obs = np.concatenate([v.ravel() for v in np.split(ref.h, [31, 62, 93, 96], axis=1)]
                                 + [ref.pad.cmd]).astype("f")
        inner = ref.inner(target, q, dq)
        bounded = np.clip(inner, cfg.low, cfg.high)
        tau = np.minimum(cfg.kp, cfg.p["kp"])*(bounded-q) - np.minimum(cfg.kd, cfg.p["kd"])*dq
        motor = cfg.kin.jacobian(z["sensor"][i,:31], inverse=True).T @ np.clip(tau, -cfg.p["effort"], cfg.p["effort"])
        for name, expected in (("observation", obs), ("raw", ref.raw), ("target", target),
                               ("inner", inner), ("bounded", bounded), ("torque", motor),
                               ("limited", np.clip(motor, -cfg.caps, cfg.caps))):
            diff = float(np.max(abs(np.asarray(getattr(out, name))[:expected.size]-expected)))
            maxima[name] = max(maxima.get(name, 0.), diff)
            require(diff <= (1e-4 if name in ("torque", "limited") else 1e-5),
                    f"Native/Python {name} mismatch at {i} ({ref.mode}) error={diff}")
    return maxima


def limits(cfg, z, outputs):
    def values(key):
        return np.array([np.asarray(getattr(o, key)) for o in outputs])
    def excursions(x, lo, hi, names):
        excess = np.maximum(np.maximum(lo-x, x-hi), 0)
        tick, axis = np.unravel_index(excess.argmax(), excess.shape)
        return dict(ticks=int(np.any(excess>0, axis=1).sum()), samples=int((excess>0).sum()),
                    worst=names[axis] if excess.max() else None, max_excess=float(excess.max()),
                    tick=int(tick) if excess.max() else None,
                    by_axis={name:dict(ticks=int((v>0).sum()), max_excess=float(v.max()))
                             for name, v in zip(names, excess.T) if v.max()>0},
                    by_mode={mode:int(np.any(excess[z["mode"]==mode]>0,axis=1).sum()) for mode in MODES})
    bounded = values("bounded")
    projected = cfg.kin.motors(bounded)
    fields = cfg.position_fields(projected, z["sensor"][:,:31])
    return dict(
        feedback_joint_rad=excursions(z["qpos"][:,7:], cfg.low, cfg.high, cfg.joints),
        feedback_motor_rad=excursions(z["sensor"][:,:31], cfg.motor_low, cfg.motor_high, cfg.motors),
        feedback_motor_hard_rad=excursions(z["sensor"][:,:31], cfg.hard_low, cfg.hard_high, cfg.motors),
        feedback_speed_rad_s=excursions(z["sensor"][:,31:62], -cfg.speed, cfg.speed, cfg.motors),
        inner_target_rad=excursions(values("inner"), cfg.low, cfg.high, cfg.joints),
        bounded_target_rad=excursions(bounded, cfg.low, cfg.high, cfg.joints),
        projected_motor_rad=excursions(projected, cfg.motor_low, cfg.motor_high, cfg.motors),
        projected_motor_hard_rad=excursions(projected, cfg.hard_low, cfg.hard_high, cfg.motors),
        bounded_motor_rad=excursions(fields,
                                     cfg.motor_low, cfg.motor_high, cfg.motors),
        preview_torque_nm=excursions(values("torque"), -cfg.caps, cfg.caps, cfg.motors),
        limited_preview_nm=excursions(values("limited"), -cfg.caps, cfg.caps, cfg.motors),
    )


def replay(cfg, yaw=0):
    z = recordings(cfg, yaw)
    packets = [packet(z, i) for i in range(3500)]
    outputs, elapsed, events = [], [], []
    with Native(cfg) as ctrl:
        for i, s in enumerate(packets):
            begin = time.perf_counter_ns()
            out = ctrl.step(s)
            elapsed.append((time.perf_counter_ns()-begin)/1e6)
            outputs.append(out)
    for i, out in enumerate(outputs):
        mode = MODES[int(out.mode)]
        if not events or events[-1][1] != mode:
            events.append([i, mode])
        require(mode == z["mode"][i] and out.frame == z["frame"][i], f"Mode/frame mismatch at {i}")
        require(out.armed == z["armed"][i] and np.max(abs(np.asarray(out.command)-z["cmd"][i])) < 1e-9,
                f"Xbox mismatch at {i}")
    require([o.model_frame for o in outputs if o.mode == 3] == list(range(960)), "Dance rows")
    errors = np.max(abs(np.array([np.asarray(o.target) for o in outputs])-expected_targets(cfg, z)), axis=1)
    require(np.max(errors) <= .005, f"Target error {errors.max()} at {errors.argmax()}")
    policy = np.array([o.policy_ms for o in outputs])
    report = dict(mode="offline", walking="MacMimic S49 100k" if cfg.mac_walk else "XSoma", motor_io=False, ticks=len(outputs), yaw_rad=yaw, events=events,
                  policy_ms=stats(policy), bridge_step_ms=stats(elapsed),
                  max_target_error_rad=float(errors.max()),
                  per_mode={m:dict(ticks=int((z["mode"]==m).sum()), policy_ms=stats(policy[z["mode"]==m]),
                                   max_target_error_rad=float(errors[z["mode"]==m].max())) for m in MODES})
    if not yaw:
        report["native_python_max_error"] = check_reference(cfg, z, outputs)
        report["limit_audit"] = limits(cfg, z, outputs)
        for key in ("bounded_target_rad", "bounded_motor_rad", "limited_preview_nm"):
            require(report["limit_audit"][key]["max_excess"] <= 1e-12,
                    f"Final native preview outside {key} limits")
        report["within_reference_limits"] = not any(v["ticks"] for v in report["limit_audit"].values())
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("release", type=Path)
    ap.add_argument("--report", type=Path)
    args = ap.parse_args()
    cfg = Config(args.release)
    report = replay(cfg)
    result = json.dumps(report, indent=2, allow_nan=False)
    if args.report:
        args.report.write_text(result+"\n")
    print(result)
