"""Compare wrist joint-limit response times in isolated MuJoCo scenes."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import Config, require
from imu import body_rotation
from rise_loop import reconstruct, run
from wrist_feedback import WristFeedback


def study(cfg, capture, reference, output):
    from motion_controller import simulation

    scene_type = simulation.Scene
    scene = scene_type(cfg.bundle)
    meta = json.loads((capture / "report.json").read_text())
    require(meta["capture_passed"] and meta["disabled_observed"] == 31, "Bad baseline")
    data = np.loadtxt(capture / "state.csv", delimiter=",", skiprows=1)
    require(data.shape == (401, 75) and np.isfinite(data).all(), "Bad measured state")
    q = cfg.kin.joints(data[-1, 3:34])
    start = reconstruct(scene, q, body_rotation(data[-1, 65:72])).qpos.copy()
    refs = {c["delay_ms"]: c for c in json.loads(reference.read_text())["cases"]}
    axes = [name.replace("_motor", "_joint") for name in WristFeedback.names]
    ids = [scene.m.joint("robot/" + name).id for name in axes]
    m = scene.m
    require(m.opt.timestep == .002 and len(set(ids)) == 4 and
            np.all(m.jnt_limited[ids]) and np.allclose(m.jnt_solref[ids], [.02, 1.]) and
            not (m.opt.disableflags & int(mj.mjtDisableBit.mjDSBL_LIMIT)), "Unexpected stop model")
    model = {name: dict(range_rad=m.jnt_range[i].tolist(), solref=m.jnt_solref[i].tolist(),
                        solimp=m.jnt_solimp[i].tolist(), margin_rad=float(m.jnt_margin[i]))
             for name, i in zip(axes, ids)}
    report = dict(scope="Offline sensitivity only", authorization=False, motor_io=False,
                  mujoco=mj.__version__, original=model, cases=[])
    for ms in (20, 10, 4):
        def trial_scene(bundle):
            trial = scene_type(bundle)
            require(ms / 1000 >= 2 * trial.m.opt.timestep, "Time constant too short")
            trial.m.jnt_solref[ids, 0] = ms / 1000
            require(np.array_equal(trial.m.jnt_range, m.jnt_range), "Limit changed")
            return trial

        for delay in (0, 6, 12, 20):
            with patch.object(simulation, "Scene", trial_scene):
                result = run(cfg, start, delay // 2, transport=True)
            if ms == 20:
                ref = refs[delay]
                require(result["steps"] == ref["steps"] and result["reason"] == ref["reason"]
                        and abs(result["min_feedback_margin_rad"] - ref["min_feedback_margin_rad"]) < 1e-8,
                        "Baseline does not reproduce qualification")
            result["stop_time_constant_ms"] = ms
            report["cases"].append(result)
            output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(ms, delay, result["reason"], result["time_s"], result["last"]["closest"],
                  result["last"]["fastest"], round(result["peak_speed_ratio"], 4), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("release", "capture", "reference", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    study(Config(args.release), args.capture, args.reference, args.output)
