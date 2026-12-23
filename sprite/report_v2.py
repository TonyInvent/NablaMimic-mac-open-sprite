"""Summarize the six frozen v2 evaluation batches without discarding failures."""

from pathlib import Path
import json
import numpy as np

from .rise_adjust import UPDATE_1000
from .v2 import ROOT, DIGEST

BATCHES = [17732, 39126, 91247, 81276, 27182, 31415]


def summarize(root):
    groups = []
    actors = None
    combined = []
    for seed in BATCHES:
        folder = root / str(seed)
        manifest = json.loads((folder / "bundle/manifest.json").read_text())
        if actors is None:
            actors = manifest["actors"]
        if (
            manifest["actors"] != actors
            or manifest["control_profile_sha256"] != DIGEST
            or manifest["seed"] != seed
            or manifest["adjustment"] != list(UPDATE_1000)
        ):
            raise ValueError(f"Mismatched candidate at {seed}")
        rows = list(map(json.loads, (folder / "trials.jsonl").read_text().splitlines()))
        if [r["index"] for r in rows] != list(range(120)):
            raise ValueError(f"Missing trials at {seed}")
        groups.append(
            dict(
                seed=seed,
                development=seed in BATCHES[:4],
                trials=len(rows),
                complete=sum(r["completed"] for r in rows),
                passed=sum(r["completed"] and r["depth"] == 0 and r["peak"] <= 1 for r in rows),
                initial_wrist_excess=sum(r.get("wrist_initial_deg", 0) > 0 for r in rows),
            )
        )
        combined.extend(rows)
    done = [r for r in combined if r["completed"]]
    new = [r for r in done if r["wrist_initial_deg"] == 0 and r["wrist_peak_deg"] > 0]
    report = dict(
        actors=actors,
        batches=groups,
        total=len(combined),
        completed=len(done),
        passed=sum(g["passed"] for g in groups),
        newly_outside=len(new),
        new_peak_deg=max((r["wrist_peak_deg"] for r in new), default=0),
        wrist_initial_excess_count=sum(g["initial_wrist_excess"] for g in groups),
        wrist_after_entry_excess_count=sum(r["wrist_after_entry_deg"] > 0 for r in done),
        wrist_target_excess_count=sum(r["wrist_target_deg"] > 0 for r in done),
        joint_after_entry_excess_count=sum(r["joint_after_entry_deg"] > 0 for r in done),
        maxima={
            field: max(r[field] for r in done)
            for field in (
                "wrist_initial_deg",
                "wrist_peak_deg",
                "wrist_target_deg",
                "wrist_after_entry_deg",
                "joint_after_entry_deg",
                "depth",
                "peak",
            )
        },
        worst_joints=sorted(set(r["worst_joint"] or "none" for r in done)),
        median_mps={k: float(np.median([r[k] for r in done])) for k in ["forward", "after"]},
    )
    return report


if __name__ == "__main__":
    print(json.dumps(summarize(ROOT / "runs/v2/v2-selected"), indent=2, allow_nan=False))
