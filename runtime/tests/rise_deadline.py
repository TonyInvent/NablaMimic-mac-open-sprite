"""Device-free V2 deadline, latching, late handoff and recorded-target parity tests."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rise_session as r
from replay import recordings, packet
from rise_preflight import faults


def recovery09_reference(cfg, sensor):
    """Evaluate the released Python controller on the old run's measured states."""
    from motion_controller.core import Controller, Feedback, Models, Pad
    ref = Controller(Models(cfg.bundle))
    geometry = r.ModelFeedback(cfg)
    guard = r.WaistRollGuard(cfg)
    expected = []
    for i, x in enumerate(sensor):
        q, dq = cfg.kin.joints(x[:31], x[31:62])
        root = r.body_rotation(x[62:])
        s = geometry.estimate(x, i == 0)
        state = Feedback(q, dq, -x[62:65][::-1], root, r.waist_rotation(root, q),
                         *(s[k] for k in ("supine", "upright", "stationary", "hip_heel", "hip_elbow")))
        target = ref.step(i / 50, state, Pad(), expected[-1] if expected else q)
        bounded = np.clip(ref.inner(target, q, dq), cfg.low, cfg.high)
        expected.append(guard.apply(x, bounded, ref.mode))
    return np.stack(expected)


def run(cfg, trial):
    assert cfg.v2 and cfg.rise_ticks == 600
    z = recordings(cfg)
    injected = faults(cfg, z)
    assert injected["rise_timeout"]["tick"] == 600
    print("Latched faults", injected, flush=True)
    with (trial / "active/supervisor.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 402
    fields = [m+suffix for suffix in ("_rad","_rad_s") for m in cfg.motors]
    fields += ["gyro_x","gyro_y","gyro_z","qw","qx","qy","qz"]
    sensor = np.array([[float(row[k]) for k in fields] for row in rows[1:]])
    targets = np.array([[float(row[j+"_requested_rad"]) for j in cfg.joints] for row in rows[1:-1]])
    # The previous trial used different rise weights. Compare new outputs with
    # the new release on identical inputs, preserving the original V2 bit check.
    if cfg.v211:
        targets = recovery09_reference(cfg, sensor[:400])
    with r.Native(cfg) as ctrl, r.XSomaCheck(cfg) as pd:
        session = r.Rise(cfg,ctrl,pd)
        outputs = np.stack([session.evaluate(i,x)[2] for i,x in enumerate(sensor)])
        error = float(np.max(np.abs(outputs[:400]-targets)))
        assert error <= (1e-5 if cfg.v211 else 0.) and pd.calls == 401 and np.isfinite(outputs).all()
        print("Recorded tick 400 accepted. Max earlier target error (rad)",error,flush=True)

    # Exercise the latest admissible start of a 50-tick upright streak.
    # This controls only the supervisory flags and is not a dynamic rollout.
    transitions = []
    with r.Native(cfg) as ctrl:
        for i in range(1001):
            s = packet(z,i if i < 400 else 380+(i-400)%20,seq=i)
            s.upright = s.stationary = int(i>=551)
            out = ctrl.step(s)
            mode = r.MODES[int(out.mode)]
            if not transitions or transitions[-1][1] != mode:
                transitions.append([i,mode])
            if 399<=i<750:
                assert out.model_frame == 349
            if i==400:
                previous = np.array(out.observation)
            if i==401:
                assert not np.array_equal(previous,np.array(out.observation))
        assert transitions == [[0,"RISE"],[750,"TRANSFER"],[900,"VELOCITY"]],transitions
    print("Late handoff",transitions,flush=True)
    with r.Native(cfg) as ctrl:
        for i in range(601):
            s = packet(z,i)
            s.upright = s.stationary = int(i>=552)
            if i<600:
                ctrl.step(s)
                continue
            try:
                ctrl.step(s)
            except RuntimeError as exc:
                assert "Rise timeout" in str(exc)
            else:
                raise AssertionError("49 samples must not confirm standing")
    return dict(timeout_ticks=600, seconds=12, injected=injected, matched_targets=targets.size,
                reference="Recovery 09 Python" if cfg.v211 else "V2 recorded targets",
                max_error_rad=error, prior_timeout_tick_accepted=True, last_frame=349,
                late_handoff=transitions, rejected_49=True, motor_io=False)


if __name__ == "__main__":
    result = run(r.Config(sys.argv[1]), Path(sys.argv[2]))
    Path(sys.argv[3]).write_text(json.dumps(result,indent=2)+"\n")

