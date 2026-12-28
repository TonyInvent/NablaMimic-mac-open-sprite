"""Replay 50 Hz recorded states through the rise supervisor without device access."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rise_session as rs
from bridge import require
from feedback_geometry import ModelFeedback


class ObservedNative(rs.Native):
    def step(self, sample):
        out = super().step(sample)
        self.raw = list(out.raw)
        self.stationary = bool(sample.stationary)
        self.upright = bool(sample.upright)
        return out


def read_trace(path, cfg):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    require([int(row["sample"]) for row in rows] == list(range(1,len(rows)+1)), "Incomplete trace")
    keys = ([name + unit for unit in ("_rad", "_rad_s") for name in cfg.motors]
            + "gyro_x gyro_y gyro_z qw qx qy qz".split())
    target = [name + "_requested_rad" for name in cfg.joints]
    # Sample one initializes the transport. Actor tick zero uses sample two.
    sensors = np.array([[float(row[k]) for k in keys] for row in rows[1:]])
    sent = np.array([[float(row[k]) if row[k] else np.nan for k in target] for row in rows[1:]])
    require(np.isfinite(sensors).all() and np.isfinite(sent[:-1]).all(), "Invalid feedback or targets")
    return sensors, sent


def run(cfg, sensors, mm):
    raw, commands, stationary, upright = [], [], [], []
    error = None
    with ObservedNative(cfg) as ctrl, rs.XSomaCheck(cfg) as pd:
        actor = rs.Rise(cfg, ctrl, pd)
        if mm != 10:
            actor.model.FOOT_CLEARANCE_M = mm / 1000
        for tick, sensor in enumerate(sensors):
            try:
                _, _, target = actor.evaluate(tick, sensor)
            except RuntimeError as exc:
                if str(exc) not in ("Rise timeout", "Unstable transition"):
                    raise
                error = str(exc)
                break
            raw.append(ctrl.raw)
            commands.append(target.copy())
            stationary.append(ctrl.stationary)
            upright.append(ctrl.upright)
        result = dict(clearance_mm=mm, ticks=len(raw), events=actor.events, error=error,
                      upright_ticks=sum(upright), stationary_ticks=sum(stationary))
    return result, np.array(raw), np.array(commands), np.array(stationary)


def compare(cfg, path):
    sensors, sent = read_trace(path, cfg)
    summary = dict(run=path.parents[1].name, samples=len(sensors),
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest(), cases=[])
    for mm in (2, 5, 10):
        result, raw, commands, stationary = run(cfg, sensors, mm)
        if mm == 2:
            ref, ref_cmd, ref_still = raw, commands, stationary
        n = min(len(raw), len(ref))
        require(n > 0 and np.isfinite(sent[:n]).all(), "Missing recorded target")
        result.update(compared_ticks=n, max_raw_diff=float(abs(raw[:n]-ref[:n]).max()),
                      max_target_diff=float(abs(commands[:n]-ref_cmd[:n]).max()),
                      max_recorded_diff=float(abs(commands[:n]-sent[:n]).max()),
                      newly_stationary=int((stationary[:n] & ~ref_still[:n]).sum()))
        summary["cases"].append(result)
    return summary


if __name__ == "__main__":
    config = rs.Config(sys.argv[1])
    require(config.v211 and config.kin.geometry and ModelFeedback.FOOT_CLEARANCE_M == .010,
            "Expected v2.1.1 CAD with 10 mm clearance")
    results = [compare(config, Path(path)) for path in sys.argv[2:]]
    print(json.dumps(results, indent=2, allow_nan=False))
    for trial in results:
        for case in trial["cases"]:
            require(case["max_raw_diff"] == case["max_target_diff"] == case["max_recorded_diff"] == 0,
                    "Replay output changed")
