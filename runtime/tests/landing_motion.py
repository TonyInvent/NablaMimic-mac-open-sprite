"""Replay the virtual Xbox sequence through the native CAD and encoded PD paths."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rise_session import Config, baseline, body_rotation, rise_loop


def run(cfg, capture, delay_ms, runtime_feedback, retry):
    from motion_controller.simulation import Scene
    from motion_controller import scenario
    from motion_controller.core import Pad
    sensor = baseline(cfg, capture)
    initial = rise_loop.reconstruct(Scene(cfg.bundle), cfg.kin.joints(sensor[:31]),
                                    body_rotation(sensor[62:])).qpos.copy()
    # Reproduce an operator releasing a rejected A hold and making a fresh
    # request. Only the virtual input changes. Preserve all admission checks.
    original = scenario.scripted

    def buttons(t):
        if 1651 <= t < 1701:
            return Pad()
        return original(t)

    result = rise_loop.run(cfg, initial, delay_ms // 2, transport=True, wrist_stop_10ms=True,
                           xbox_replay=True, runtime_feedback=runtime_feedback,
                           pad_source=buttons if retry else original)
    result.update(walking_policy=cfg.walking_policy, ankle_geometry=cfg.kin.geometry,
                  hardware_io=False, capture=capture.name, retry=retry)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release")
    parser.add_argument("capture", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--delay-ms", type=int, choices=range(0,20,2), required=True)
    parser.add_argument("--runtime-feedback", action="store_true",
                        help="Use the real supervisor's support estimator on simulated motor and IMU data.")
    parser.add_argument("--retry", action="store_true",
                        help="Release A for one second after the first complete hold and press again.")
    args = parser.parse_args()
    r = run(Config(args.release), args.capture, args.delay_ms, args.runtime_feedback, args.retry)
    args.out.write_text(json.dumps(r, indent=2, allow_nan=False)+"\n")
    print({k:r[k] for k in ("events", "time_s", "passed", "reason", "peak_speed_ratio",
                            "min_feedback_margin_rad", "dance_frames", "walking_ticks",
                            "final_stationary_ticks", "steps")})
    print(r["forward_m_s"] if r["passed"] else r["last"])
    sys.exit(not r["passed"])
