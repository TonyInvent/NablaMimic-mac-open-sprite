"""Check split isolation, paired results and model identity. Package only offline simulations."""

from pathlib import Path
from collections import Counter
import hashlib
import json
import tarfile

import numpy as np
import onnx

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/recovery"
BASE = ROOT / "runs/v2/unpacked"
REPORT = ROOT / "results/controller-v2/recovery"
REPORT.mkdir(exist_ok=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(key):
    return [json.loads(s) for s in (RUN / (key + ".jsonl")).read_text().splitlines()]


def last(key):
    return json.loads((RUN / (key + ".log")).read_text().splitlines()[-1])


def summary(rows):
    assert len(rows) == 120 and [x["index"] for x in rows] == list(range(120))
    return dict(
        count=len(rows),
        status=Counter(r["status"] for r in rows),
        speed_flags_50hz=sum(x["peak50"] > 1 for x in rows),
        wrist_flags_50hz=sum(x["wrist_deg"] > 0 for x in rows),
        max_wrist_deg=max(r["wrist_deg"] for r in rows),
        averages={
            key: float(np.mean([r[key] for r in rows if r[key] is not None]))
            for key in ["height", "omega", "knee", "knee_clipped", "both", "roll_rms"]
        },
        failures=[
            r["index"] for r in rows if r["status"] not in ("balance", "sequence")
        ],
    )


def audit():
    sets = [np.load(RUN / (s + ".npy")) for s in ("train", "dev", "test")]
    assert len(np.unique(np.concatenate(sets), axis=0)) == sum(map(len, sets)) == 328
    data = {
        "training": json.loads((RUN / "training.json").read_text()),
        "synthetic": {},
        "regression": {},
        "heldout": {},
    }
    tests = {
        "v2": load("original-test"),
        "rise_only": load("rise-only"),
        "base_8": load("matched-test")[:120],
        "all_8": load("matched-test")[120:],
    }
    gain = load("gains-test")
    for i, g in enumerate(["original_gains", "roll_only_8", "all_10_030"]):
        tests[g] = gain[120 * i : 120 * (i + 1)]
    for key, rows in tests.items():
        for ref, row in zip(tests["v2"], rows, strict=True):
            assert all(
                ref[k] == row[k]
                for k in [
                    "index",
                    "stress",
                    "kick",
                    "mu",
                    "armature",
                    "delay_ms",
                    "yaw_cap",
                ]
            )
        data["synthetic"][key] = summary(rows)
    data["sequences"] = {
        k: summary(rows)
        for k, rows in [
            ("v2", load("v2-sequences")[:120]),
            ("rise_only", load("v2-sequences")[120:]),
            ("all_8", load("clean-test")),
        ]
    }
    for key, suffix in [("rise_only", "-rise"), ("all_8", "")]:
        folder = RUN / ("offline" + suffix)
        bundle = folder / "bundle"
        meta = json.loads((bundle / "manifest.json").read_text())
        assert all(
            sha(bundle / name) == digest
            for name, digest in {**meta["actors"], **meta["hashes"]}.items()
        )
        if suffix:
            for file in [
                "profile.npz",
                "scene.mjb",
                "velocity.onnx",
                "dance.onnx",
                "starts.npy",
            ]:
                assert sha(bundle / file) == sha(BASE / "bundle" / file)
        assert sha(bundle / "rise.onnx") == sha(RUN / "models/opt09.onnx")
        for f in (BASE / "motion_controller").glob("*.py"):
            if f.name != "candidate_pins.py":
                assert sha(f) == sha(folder / "motion_controller" / f.name)
        rows = load("regression" + suffix)
        assert len(rows) == len({(r["seed"], r["index"]) for r in rows}) == 720
        good = [r for r in rows if r["completed"]]
        replay = last("replay" + suffix)
        assert (
            replay["ticks"] == 3500
            and replay["max_target_error_rad"] == 0
            and not replay["motor_io"]
        )
        endurance = last("endurance" + suffix)
        assert endurance["dance"] == 1920 and endurance["stable"] >= 20
        data["regression"][key] = dict(
            actors=meta["actors"],
            completed=len(good),
            speed_flags=sum(x["peak"] > 1 for x in good),
            contacts=[
                (r["seed"], r["index"], r["depth"]) for r in good if r["depth"] > 0
            ],
            peaks=max(r["peak"] for r in good),
            wrist_after_entry=sum(r["wrist_after_entry_deg"] > 0 for r in good),
            wrist_initial=sum(r["wrist_initial_deg"] > 0 for r in good),
            joint_max_after_entry=max(r["joint_after_entry_deg"] for r in good),
            worst=Counter(x["worst_joint"] for x in good),
            passed=sum(r["depth"] == 0 and r["peak"] <= 1 for r in good),
            forward=float(np.median([r["forward"] for r in good])),
            after=float(np.median([r["after"] for r in good])),
            replay=replay,
            endurance=endurance,
        )
        hold = json.loads((RUN / ("heldout" + suffix + ".json")).read_text())
        assert hold["candidate"] == meta["actors"] and len(hold["trials"]) == 45
        data["heldout"][key] = dict(
            clipped=hold["frozen_knee_clipped"],
            restarts={
                str(i): sum(
                    r["result"] == "balance" and r["start"] == i for r in hold["trials"]
                )
                for i in range(230, 271, 10)
            },
        )
    (REPORT / "summary.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    return data


def package(suffix):
    folder = RUN / ("offline" + suffix)
    kind = (
        "Rise model only, original v2 gains and companion policies"
        if suffix
        else "Three retrained policies, all six simulation wrists at 8 / 0.35"
    )
    (folder / "README.md").write_text(
        f"""# Recovery 09 • {kind}

Offline research candidate only. Use the existing v2 Python environment with NumPy, ONNX Runtime CPU and MuJoCo 3.17.0 for simulation. The bundled launcher has no CAN or motor output. Do not install this archive over a v2 release. Its pins are specific to this experiment. The hardware failure remains unresolved. See summary.json for the paired results and remaining angle and self-contact issues.

```bash
shasum -a 256 -c SHA256SUMS
bash opensprite-motion.sh --replay
bash opensprite-motion.sh --sim
bash opensprite-motion.sh --endurance
```
"""
    )
    (folder / "summary.json").write_bytes((REPORT / "summary.json").read_bytes())
    paths = sorted(
        p
        for p in folder.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.name != "SHA256SUMS"
    )
    sums = folder / "SHA256SUMS"
    sums.write_text("".join(f"{sha(f)}  {f.relative_to(folder)}\n" for f in paths))
    archive = RUN / ("recovery09" + suffix + "-offline.tar.gz")
    with tarfile.open(archive, "w:gz") as z:
        for f in paths + [sums]:
            z.add(f, arcname=str(f.relative_to(folder)))
    print(sha(archive), archive.name)


def checkpoint():
    orig = ROOT / "runs/v2/lafan40/ckpt/actor_001000.npz"
    with np.load(orig) as z:
        params = dict(z)
    graph = onnx.load(RUN / "models/opt09.onnx").graph
    weights = {t.name: onnx.numpy_helper.to_array(t) for t in graph.initializer}
    params["actor/['dec'][4][0]"] = weights["w4"]
    meta = json.loads(params["__meta__"].tobytes())
    meta.update(
        actor="recovery09",
        source_ema_sha256=sha(orig),
        scope="Supine A only",
        generations=10,
    )
    params["__meta__"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    np.savez(RUN / "actor_recovery09.npz", **params)


if __name__ == "__main__":
    audit()
    checkpoint()
    for suffix in ("-rise", ""):
        package(suffix)
