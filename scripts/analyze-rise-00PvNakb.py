"""Offline V2 rise diagnostics. Use the extracted, trusted V2 release as the runtime."""

import argparse
import csv
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/controller-v2/hardware/00PvNakb"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "package", type=Path, help="Trusted extracted opensprite-motion-v2 directory"
)
parser.add_argument(
    "--sweep", action="store_true", help="Run the additional offline MuJoCo trials"
)
args = parser.parse_args()
PACKAGE = args.package.resolve()
BUNDLE = PACKAGE / "bundle"
assert json.loads((BUNDLE / "manifest.json").read_text()) == json.loads(
    (DATA / "release-manifest.json").read_text()
)
sys.path.insert(0, str(PACKAGE))
from motion_controller.core import Controller, Models, Pad
from motion_controller.simulation import Scene


def read(name):
    with (DATA / name).open() as f:
        return list(csv.DictReader(f, delimiter="\t" if name.endswith(".tsv") else ","))


def cols(rows, names):
    return np.array([[float(r[k]) for k in names] for r in rows])


models = Models(BUNDLE)
scene = Scene(BUNDLE)
m = scene.m
p = models.p
rows = read("replays/robot.csv")
frames = read("active/supervisor.csv")[1:]
kin = read("active/kinematics.tsv")
motors = [j["name"] for j in kin[:31]]
joints = [j["name"] for j in kin[31:]]
assert list(p["joints"]) == joints

inv = cols(kin[31:], ["c" + str(i) for i in range(31)])
q = cols(rows, joints)
dq = cols(frames, [k + "_rad_s" for k in motors]) @ inv.T
angles = cols(frames, [k + "_rad" for k in motors])
np.testing.assert_allclose(
    (angles - cols(kin[:31], ["offset_or_effort"]).T) @ inv.T, q, atol=1e-10
)
target = cols(frames[:400], [k + "_requested_rad" for k in joints])
# Fixed IMU to pelvis mounting rotation inferred from the trace and checked by playback.
gyro = -cols(frames, ["gyro_" + x for x in "zyx"])
rot = (
    Rotation.from_quat(cols(frames, ["q" + x for x in "xyzw"])).as_matrix()
    @ -np.eye(3)[::-1]
)
quat = Rotation.from_matrix(rot).as_quat()[:, [3, 0, 1, 2]]
h, z = cols(rows, ["inferred_root_height_m", "root_Rzz"]).T
np.testing.assert_allclose(z, rot[:, 2, 2], atol=1e-9)


def observed(i, d):
    d.qpos[:] = np.r_[0, 0, h[i], quat[i], q[i]]
    d.qvel[:] = np.r_[0, 0, 0, gyro[i], dq[i]]
    mj.mj_forward(m, d)
    s = scene.feedback(d, i == 0)
    s.upright = bool(int(rows[i]["upright"]))
    s.stationary = bool(int(rows[i]["stationary"]))
    return s


bounds = cols(read("active/joints.tsv"), ["position_min_rad", "position_max_rad"]).T
timings = {"instant": np.zeros(400, dtype=int)}
with np.load(DATA / "replays/timing.npz") as a:
    timings.update(
        first=np.rint(a["first_call_ns"].min(1) / 2e6).astype(int),
        last=np.rint(a["tx_receipt_ns"].max(1) / 2e6).astype(int),
    )
OUT = ROOT / "results/controller-v2/analysis-00PvNakb"
OUT.mkdir(exist_ok=True)


def save(name, records):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def playback(n=400):
    d = mj.MjData(m)
    c = Controller(models)
    pre, post = [], []
    for i in range(n):
        s = observed(i, d)
        cmd = c.step(i / 50, s, Pad(), s.q)
        pre.append(cmd)
        post.append(np.clip(c.inner(cmd, s.q, s.dq), *bounds))
    if n == 400:
        try:
            c.step(8, observed(400, d), Pad(), q[400])
        except RuntimeError as e:
            assert str(e) == "Rise timeout"
        else:
            raise AssertionError("Missing failure")
    return c, np.asarray(pre), np.asarray(post)


def trial(job):
    # In-memory physics sweep only. Do not edit the pinned profile or controller.
    path, delay, mu, gain, inertia, wrist_ms, start, vscale, index, *override = job
    yaw_cap = override[0] if override else 5
    lag_ms = override[1] if len(override) > 1 else 0
    env = Scene(BUNDLE)
    model = env.m
    model.geom_friction[env.floor, 0] = mu
    # Sweep the plant saturation only. The software envelope stays at 5 Nm.
    model.actuator_forcerange[13] = model.jnt_actfrcrange[14] = [-yaw_cap, yaw_cap]
    roll = np.array([20, 27])
    model.dof_armature[roll + 6] = inertia
    if gain != "v2":
        ids = roll if gain.startswith("roll") else np.array([18, 19, 20, 25, 26, 27])
        kp, kd = (8, 0.35) if gain.endswith("8") else (10, 0.30)
        model.actuator_gainprm[ids, 0] = kp
        model.actuator_biasprm[ids, 1:3] = [-kp, -kd]
    if wrist_ms != 20:
        for j in range(model.ngeom):
            if "wrist" in model.geom(j).name:
                model.geom_solref[j, 0] = wrist_ms * 0.001
    mj.mj_setConst(model, mj.MjData(model))
    d = mj.MjData(model)
    c = Controller(models)
    if index < 0:
        d.qpos[:] = np.r_[0, 0, h[start], quat[start], q[start]]
        d.qvel[3:] = np.r_[gyro[start], dq[start]]
        if start:
            c, prior, _ = playback(start)
            mj.mj_forward(model, d)
            # Translation is unknown. Bracket zero and a planted lowest point.
            foot = min(
                env.feet,
                key=lambda j: mj.mj_geomDistance(model, d, env.floor, j, 2, None),
            )
            points = np.empty(6)
            mj.mj_geomDistance(model, d, env.floor, foot, 2, points)
            jac = np.empty((3, model.nv))
            mj.mj_jac(model, d, jac, None, points[3:], model.geom_bodyid[foot])
            d.qvel[:3] = -vscale * (jac @ d.qvel)
    else:
        d.qpos[:] = env.starts[index]
    velocity = d.qvel[:3].copy()
    prev = (
        (target[start - 1] if path == "hold" else prior[-1])
        if start
        else d.qpos[7:].copy()
    )
    d.ctrl[:] = prev
    mj.mj_forward(model, d)
    traj = []
    bilateral = 0
    previous_tau = np.zeros(31)
    beta = np.exp(-2 / lag_ms) if lag_ms else 0
    status = "end"
    transfer = walk = None
    for t in range(start, 850):
        s = env.feedback(d, t == 0)
        try:
            u = c.step(t / 50, s, Pad(), d.ctrl)
        except RuntimeError as e:
            status = str(e)
            break
        req = np.clip(c.inner(u, s.q, s.dq), *bounds) if path == "hold" else u
        if 250 <= t <= 280:
            ground = {
                int(g)
                for contact in d.contact
                if env.floor in contact.geom
                for g in contact.geom
                if g != env.floor
            }
            bilateral += int(ground == env.feet)
        traj.append(
            [
                t,
                d.qpos[2],
                s.root[2, 2],
                s.upright,
                s.stationary,
                s.q[3],
                u[3],
                req[3],
                s.dq[20],
                s.dq[27],
                s.q[9],
                s.q[27],
                s.q[13],
                np.linalg.norm(s.gyro),
            ]
        )
        if c.mode == "TRANSFER" and transfer is None:
            transfer = t
        if c.mode == "VELOCITY":
            if walk is None:
                walk = t
            if t >= walk + 100:
                status = "balance" if c.still >= 20 else "unsettled"
                break
        # The 400 measured delays stop at tick 399. Use fixed 12 ms afterward.
        lag = timings[delay][t] if t < 400 else (0 if delay == "instant" else 6)
        for k in range(10):
            v = prev if k < lag else req
            d.ctrl[:] = v if path == "hold" else c.inner(v, d.qpos[7:], d.qvel[6:])
            if lag_ms:
                # Sensitivity test only. Emulate first-order torque lag with an equivalent
                # PD target. The ankle servos keep their original 500 Hz response.
                center = d.qpos[7:] + p["kd"] / p["kp"] * d.qvel[6:]
                tau = np.clip(p["kp"] * (v - center), *model.actuator_forcerange.T)
                smoothed = beta * previous_tau + (1 - beta) * tau
                smoothed[[4, 5, 10, 11]] = tau[[4, 5, 10, 11]]
                d.ctrl[:] = center + smoothed / p["kp"]
                previous_tau = smoothed
            mj.mj_step(model, d)
        prev = req.copy()
    a = np.asarray(traj)
    marker = lambda i, j: (
        round(float(a[i - start, j]), 5) if start <= i < start + len(a) else None
    )
    upright = a[a[:, 3] == 1, 0]
    push = a[(a[:, 0] >= 250) & (a[:, 0] <= 280)]
    yaw_error = (
        np.sqrt(np.mean((a[75:101, 12] - q[75:101, 13]) ** 2))
        if not start and len(a) > 100
        else None
    )
    return (
        dict(
            added_lag_ms=lag_ms,
            both_feet_ticks_250_280=bilateral,
            plant_yaw_cap=yaw_cap,
            yaw_rmse_75_100=yaw_error,
            path=path,
            delay=delay,
            floor=mu,
            gain=gain,
            roll_inertia=inertia,
            wrist_geom_ms=wrist_ms,
            start=start,
            velocity_scale=vscale,
            velocity_norm=round(float(np.linalg.norm(velocity)), 4),
            pose=index,
            first=int(upright[0]) if len(upright) else None,
            confirm=c.up or None,
            transfer=transfer,
            velocity=walk,
            result=status,
            h250=marker(250, 1),
            h270=marker(270, 1),
            h280=marker(280, 1),
            knee270=marker(270, 5),
            knee280=marker(280, 5),
            roll_rms_push=(
                round(float(np.mean(push[:, 8:10] ** 2) ** 0.5), 4)
                if len(push)
                else None
            ),
            roll_rms_hold=(
                round(
                    float(
                        np.mean(a[(a[:, 0] >= 350) & (a[:, 0] < 450), 8:10] ** 2) ** 0.5
                    ),
                    4,
                )
                if a[-1, 0] >= 449
                else None
            ),
        ),
        a,
    )


def sweep():
    from concurrent.futures import ProcessPoolExecutor

    jobs = [
        (path, lag, mu, "v2", 0.005, 20, 0, 0, -1)
        for path in ("inner", "hold")
        for lag in timings
        for mu in (0.85, 1.0, 1.15)
    ]
    jobs += [
        ("hold", "last", mu, "v2", 0.005, 20, i, v, -1)
        for i in (230, 240, 250, 260, 270)
        for v in (0, 0.5, 1)
        for mu in (0.85, 1.0, 1.15)
    ]
    jobs += [
        ("hold", lag, 1.0, g, I, 10, 0, 0, -1)
        for lag in ("first", "last")
        for g in ("v2", "roll10", "all10", "roll8", "all8")
        for I in (0.005, 0.001, 0.0005)
    ]
    jobs += [
        ("hold", "last", 1.0, g, 0.005, 10, 0, 0, j)
        for j in range(8)
        for g in ("v2", "roll10", "all10", "roll8", "all8")
    ]
    jobs += [
        ("hold", lag, mu, "v2", 0.005, 20, 0, 0, -1, cap)
        for cap in (10, 15, 36)
        for lag in timings
        for mu in (0.85, 1.0, 1.15)
    ]
    jobs += [
        ("hold", lag, mu, "v2", 0.005, 20, 0, 0, -1, cap, ms)
        for cap in (5, 10)
        for lag in ("first", "last")
        for mu in (0.85, 1.0, 1.15)
        for ms in (2, 4, 8)
    ]
    with ProcessPoolExecutor(5) as pool:
        records = []
        for r, a in pool.map(trial, jobs):
            records.append(r)
            if len(records) <= 18 or len(records) % 10 == 0:
                print(
                    len(records),
                    r["result"],
                    r["first"],
                    r["h270"],
                    r["knee270"],
                    flush=True,
                )
            if r["floor"] == 1.0 and (
                len(records) <= 18
                or (r["plant_yaw_cap"] == 15 and r["delay"] == "last")
            ):
                np.savetxt(
                    OUT
                    / (
                        ("yaw15-" if r["plant_yaw_cap"] == 15 else "")
                        + r["path"]
                        + "-"
                        + r["delay"]
                        + ".csv"
                    ),
                    a,
                    delimiter=",",
                    comments="",
                    fmt="%.7g",
                    header="tick,height,Rzz,upright,stationary,left_knee,pre_envelope,outer_target,dq_Lroll,dq_Rroll,right_knee,right_roll,waist_yaw,gyro_norm",
                )
    assert len(records) == len(jobs) == 196
    save("experiments.csv", records)


def rms(a):
    return float(np.mean(np.square(a)) ** 0.5)


def summarize():
    _, pre, post = playback()
    err = np.abs(post - target)
    assert np.all(err[:, 3] < 5e-6)
    assert np.all(np.abs(post - target)[:, np.arange(31) != 12] < 5e-6)
    print("Target residual above 5 microradians", np.argwhere(err > 5e-6).tolist())
    print("Max remaining residual", err[err <= 5e-6].max())
    cases = json.loads((DATA / "replays/models.json").read_text())
    refs = {name: read("replays/" + name + ".csv")[:401] for name in cases}
    fields = ["inferred_root_height_m", "root_Rzz", *joints]
    sims = np.stack([cols(r, fields) for r in refs.values()])
    real = cols(rows, fields)
    gates = []
    for name, trace in [("robot", rows), *refs.items()]:
        info = cases.get(name, {})
        u, st = cols(trace, ["upright", "stationary"]).T
        spans = np.flatnonzero(np.diff(np.r_[0, u, 0])).reshape(-1, 2)
        i = int(spans[0, 1])
        reason = []
        if i <= 400:
            r = trace[i]
            if not int(r["feet_only"]):
                reason.append("support")
            if float(r[fields[0]]) <= 0.38:
                reason.append("height")
            if float(r[fields[1]]) <= 0.90:
                reason.append("tilt")
        ev = {v: k for k, v in info.get("events", [])}
        gates.append(
            dict(
                trace=name,
                first_geometric=spans[0, 0],
                native_first=info.get("first_upright_tick"),
                longest_401=max(b - a for a, b in spans),
                first_loss=i if i <= 400 else None,
                cause="+".join(reason),
                stationary_samples_401=int(st.sum()),
                transfer=ev.get("TRANSFER"),
                velocity=ev.get("VELOCITY"),
                status=info.get("reason", "Rise timeout"),
            )
        )
    save("gates.csv", gates)
    diffs = []
    for a, b in [
        (75, 100),
        (175, 220),
        (230, 249),
        (240, 290),
        (250, 260),
        (250, 280),
        (261, 280),
        (281, 300),
        (350, 399),
    ]:
        for j, field in enumerate(fields):
            window = slice(a, b + 1)
            diff = real[window, j] - sims[:, window, j]
            e = np.mean(diff**2, axis=1) ** 0.5
            rec = dict(
                start=a,
                end=b,
                field=field,
                **dict(zip(refs, e)),
                median_rmse=np.median(e),
                prev_request_rmse="",
                changed_by_envelope="",
            )
            if j >= 2:
                k = j - 2
                rec.update(
                    prev_request_rmse=rms(q[window, k] - target[a - 1 : b, k]),
                    changed_by_envelope=int(
                        np.count_nonzero(abs(pre[window, k] - post[window, k]) > 1e-5)
                    ),
                )
            diffs.append(rec)
    save("windows.csv", diffs)
    trace = []
    d = mj.MjData(m)
    tau = cols(frames, ["left_knee_motor_feedback_nm", "waist_yaw_motor_feedback_nm"])
    for i in range(401):
        observed(i, d)
        rec = dict(tick=i, s=i / 50)
        for j, label in [
            (0, "height"),
            (1, "Rzz"),
            (5, "knee"),
            (11, "right_knee"),
            (15, "waist_yaw"),
            (29, "right_roll"),
        ]:
            x = sims[:, i, j]
            rec.update(
                {
                    label: real[i, j],
                    label + "_min": min(x),
                    label + "_max": max(x),
                    label + "_median": np.median(x),
                }
            )
        rec.update(
            gyro_norm=np.linalg.norm(gyro[i]),
            knee_velocity=dq[i, 3],
            knee_feedback_nm=tau[i, 0],
            waist_yaw_motor_nm=tau[i, 1],
            knee_pre=pre[i, 3] if i < 400 else None,
            knee_post_check=post[i, 3] if i < 400 else None,
            knee_logged=target[i, 3] if i < 400 else None,
            knee_pd_proxy=(
                130 * (target[i, 3] - q[i, 3]) - 5 * dq[i, 3] if i < 400 else None
            ),
        )
        for gid in sorted(scene.feet):
            rec[m.geom(gid).name.split("/")[1].split("_")[0] + "_sole_gap_m"] = (
                mj.mj_geomDistance(m, d, scene.floor, gid, 2, None)
            )
        trace.append(rec)
    save("aligned.csv", trace)


if __name__ == "__main__":
    summarize()
    if args.sweep:
        sweep()
