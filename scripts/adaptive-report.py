"""Validate pairing and report each evaluation cohort without mixing pilot runs."""

from collections import Counter
from pathlib import Path
import json
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/adapt"
DATA = ROOT / "results/adaptive-rise"


def load(key):
    return [json.loads(x) for x in (DATA / (key + ".jsonl")).read_text().splitlines()]


def summarize(rows):
    return dict(
        n=len(rows),
        status=Counter(r["status"] for r in rows),
        hip_behind_20cm=sum(r["hip_min_m"] < -0.20 for r in rows),
        speed_flags=sum(r["speed_ratio"] > 1 for r in rows),
        wrist_flags=sum(r["wrist_deg"] > 0 for r in rows),
        feedback_used=(
            sum(r.get("active", 0) > 0 for r in rows) if "active" in rows[0] else None
        ),
    )


def paired(test, n):
    groups = {}
    for row in test:
        groups.setdefault(row["name"], []).append(row)
    for rows in groups.values():
        assert [r["index"] for r in rows] == list(range(n))
        for x, y in zip(groups["baseline"], rows, strict=True):
            assert all(x[k] == y[k] for k in ("kick", "speed", "spin", "stress"))
    return {key: summarize(r) for key, r in groups.items()}


def main():
    report = {}
    for mode in ("balance", "sequence"):
        report[mode] = paired(
            [
                row
                for name in ("baseline", "fixed", "feedback", "adaptive")
                for row in load(f"new-{name}-{mode}")
            ],
            120,
        )
    report["repeat"] = paired(load("repeat"), 240)
    report["forward"] = paired(load("forward"), 120)
    for name in ("base", "candidate"):
        standard = load("standard-" + name)
        assert len(standard) == 120
        report[name] = dict(
            standard_passed=sum(
                r["completed"] and r["peak"] <= 1 and not r["depth"] for r in standard
            ),
            max_joint_excursion_deg=max(r["joint_after_entry_deg"] for r in standard),
            timing=Counter(r["status"] for r in load("schedules") if r["name"] == name),
            restarts={
                str(t): sum(
                    r["variant"] == name
                    and r["start"] == t
                    and r["result"] == "balance"
                    for r in load("restarts")
                )
                for t in range(210, 271, 10)
            },
        )
    poses = np.concatenate(
        [np.load(OUT / (s + ".npy")) for s in ("new", "repeat")]
        + [np.load(ROOT / "runs/recovery" / (s + ".npy")) for s in ("train", "dev")]
    )
    assert len(np.unique(poses, axis=0)) == len(poses)
    for name in ["endurance", "replay"]:
        report[name] = json.loads((OUT / (name + ".json")).read_text())
    report["sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            OUT / "adaptive-rise-offline.tar.gz",
            DATA / "adaptive-rise.mp4",
            *sorted((OUT / "candidate/bundle").glob("*.onnx")),
        ]
    }
    (DATA / "validation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
