"""Static orientation, mount, fault and shadow integration regression tests."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import Config, Native, require
from imu import Fusion, body_rotation, waist_rotation
from replay import recordings, packet
from shadow import Shadow
import check


def startup(pose, accel, gyro=(2,-1,1), hz=400):
    with Fusion(pose) as f:
        for i in range(5*hz+1):
            data = f.add(1+i*(10**9//hz), [*accel, *gyro])
            require((data is None) == (i < 5*hz), "Incorrect calibration duration")
        require(max(map(abs, data["imu_p0"][:3])) < 1e-10, "Bias not removed")
        root = body_rotation(data["imu_p0"])
        np.testing.assert_allclose(root[2], data["up_body"], atol=1e-12)
        np.testing.assert_allclose(root.T @ root, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(root), 1, atol=1e-12)
        changed = f.add(5_000_000_001+10**9//hz, [*accel, 5, 3, -4])
        require(data["gyro_bias_body_rad_s"] == changed["gyro_bias_body_rad_s"], "Bias changed in motion")
        return root


def rejects(func, expected):
    try:
        func()
    except (ValueError, RuntimeError) as exc:
        require(expected in str(exc), str(exc))
        return
    raise AssertionError(f"Expected failure {expected}")


def run(cfg):
    z = recordings(cfg)
    check.cfg, check.z = cfg, z
    face = [0,0,-8192]
    vertical = [-8192,0,0]
    nominal = startup("supine", face, hz=800)
    with Fusion("supine") as f:
        for i in range(501):
            require(f.add(1+i*10_000_000, face+[0]*3) is None, "Sparse window accepted")
    with Fusion("supine") as f:
        for i in range(4000):
            require(f.add(1+i*1_250_000, face+[0]*3) is None, "Early completion")
        rejects(lambda: f.add(5_000_000_001, face+[150,0,0]), "keep IMU still")
    np.testing.assert_allclose(nominal[2], [1,0,0], atol=1e-12)
    np.testing.assert_allclose(startup("sling", vertical), np.eye(3), atol=1e-12)
    for counts in ([1,0,-8192], [-1,0,-8192], [0,1,-8192], [0,-1,-8192]):
        require(np.max(abs(startup("supine", counts)-nominal)) < .0002, "Near-vertical heading jump")
    rejects(lambda: startup("supine", vertical), "orientation")
    rejects(lambda: startup("supine", [0,0,8192]), "orientation")
    rejects(lambda: startup("supine", [0,8192,0]), "orientation")
    rejects(lambda: startup("sling", face), "orientation")
    rejects(lambda: startup("supine", face, (150,0,0)), "keep IMU still")
    with Fusion("supine") as f:
        f.add(1, face+[0]*3)
        rejects(lambda: f.add(31_000_001, face+[0]*3), "timestamp")
        rejects(lambda: f.add(32_000_001, face+[0]*3), "latched")
    with Fusion("supine") as f:
        for i in range(50):
            f.add(1+i*10_000_000, face+[10*(-1)**i,0,0])
        rejects(lambda: f.add(500_000_001, face+[10,0,0]), "not stationary")

    starts = np.load(cfg.bundle / "starts.npy", allow_pickle=False)
    errors = []
    for w,x,y,a in starts[:,3:7]:
        expected = np.array([2*(x*a-w*y), 2*(y*a+w*x), 1-2*(x*x+y*y)])
        counts = np.rint(-8192*expected[::-1]).astype(int).tolist()
        measured = startup("supine", counts)[2]
        errors.append(float(np.degrees(np.arccos(np.clip(measured @ expected,-1,1)))))
    require(len(errors) == 120 and max(errors) < .01, "Static orientation mismatch")
    waist_error = max(float(np.max(abs(waist_rotation(r,q[7:])-w)))
                      for r,q,w in zip(z["root"],z["qpos"],z["waist"]))
    require(waist_error < 1e-12, "Waist kinematics")

    with Native(cfg) as ctrl, Fusion("sling") as f:
        rejects(lambda: Shadow(cfg,ctrl,fusion=f), "Sling diagnostics")
    with Native(cfg) as ctrl:
        s = packet(z, 0)
        s.sensor[65:] = [0, 2**-.5, 0, -2**-.5]
        rejects(lambda: ctrl.step(s), "Supine placement")
    with Native(cfg) as ctrl, Fusion("supine") as f:
        stream = Shadow(cfg, ctrl, fusion=f)
        base = 1_000_000_000
        for i in range(251):
            ns = base+i*20_000_000
            batch = [[ns+1_250_000*j,*face,2,-1,1] for j in range(16)]
            now = batch[-1][0]+1_000_000
            event = dict(imu_raw=batch, imu_rx_ns=now-1_000_000)
            if i < 250:
                r = stream.update(event, lambda: now)
                require(not r["calibrated"], "Early bias completion")
            else:
                # Synthetic zero encoders only exercise the software interface.
                data, _ = check.record(0)
                del data["imu_p0"], data["waist"]
                event.update(data)
                import base64
                buf = bytearray(base64.b64decode(event["state_b64"]))
                buf[16:24] = (now-1_000_000).to_bytes(8,"little")
                event["state_b64"] = base64.b64encode(buf)
                event["estimate_ns"] = now-1_000_000
                r = stream.update(event, lambda: now)
                require(r["mode"] == "RISE" and not r["motor_io"], "Raw IMU bridge")
    return dict(imu_source="synthetic_static_counts", static_poses=len(errors),
                calibration_seconds=5, tested_rates_hz=[400,800], sparse_window_rejected=True,
                last_sample_motion_rejected=True,
                max_up_error_deg=max(errors), max_waist_matrix_error=waist_error,
                waist_samples=len(z["root"]), gyro_bias_frozen=True, wrong_pose_rejected=True,
                motion_and_gap_rejected=True, raw_shadow_entry=True, sling_policy_blocked=True,
                motor_io=False)


if __name__ == "__main__":
    print(json.dumps(run(Config(sys.argv[1])), indent=2))
