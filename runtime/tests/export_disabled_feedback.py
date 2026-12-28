"""Decode a completed zero-gain capture without opening devices."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import load_table, require


def export(folder):
    motors = load_table("motors")
    summary = json.loads((folder / "motors.json").read_text())
    can = json.loads((folder / "can.json").read_text())
    require(summary["passed"] and can["passed"] and summary["disabled_observed"] == 31
            and can["enable_attempts"] == can["nonzero_gain_or_feedforward_tx"] == 0,
            "Expected a verified disabled capture")
    axes = [m["motor_name"] for m in motors]
    require(axes == [m["name"] for m in summary["motors"]], "Motor inventory mismatch")
    counts = np.zeros(31, dtype=int)
    selected = {j: [] for j, n in enumerate(axes) if "wrist_" in n or "waist_" in n}
    trace = []
    start = None
    with (folder / "can.csv").open() as f:
        for row in csv.DictReader(f):
            j = int(row["motor_index"])
            require(0 <= j < 31, "Invalid motor index")
            b = bytes.fromhex(row["payload_hex"])
            m = motors[j]
            require(len(b) == 8 and b[0] == int(m["can_id"]), "ID mismatch or motor not disabled")
            counts[j] += 1
            stamp = int(row["monotonic_ns"])
            if start is None:
                start = stamp
            if j not in selected:
                continue
            raw = (256*b[1]+b[2], 16*b[3]+(b[4] >> 4), (b[4] & 15)*256+b[5])
            values = []
            for code, field, unit, full in zip(raw, ("position", "velocity", "torque"),
                                                ("rad", "rad_s", "nm"), (65535, 4095, 4095)):
                low = float(m[f"{field}_min_{unit}"])
                high = float(m[f"{field}_max_{unit}"])
                values.append(low+(high-low)*code/full)
            selected[j].append(values)
            trace.append(((stamp-start)/1e9, stamp, axes[j], *values, b[6], b[7]))
    require(counts.tolist() == [m["rx"] for m in summary["motors"]], "Incomplete capture")
    stats = []
    for j, samples in selected.items():
        q, v, t = np.array(samples).T
        ref = summary["motors"][j]
        require(np.allclose([q[-1], abs(v).max(), abs(t).max()],
                            [ref["last_position_rad"], ref["peak_speed_rad_s"], ref["peak_torque_nm"]],
                            atol=1e-9, rtol=0), "Decoded feedback disagrees with capture report")
        stats.append((axes[j], len(q), q.min(), q.max(), abs(v).max(), abs(t).max()))
    for stem, names, data in (
        ("wrist_waist_trace", "elapsed_s monotonic_ns motor position_rad velocity_rad_s feedback_nm mos_c rotor_c", trace),
        ("wrist_waist_summary", "motor samples min_rad max_rad peak_abs_rad_s peak_abs_feedback_nm", stats),
    ):
        with (folder / (stem + ".csv")).open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(names.split())
            writer.writerows(data)
    print(f"Verified {counts.sum()} replies and exported {len(trace)} wrist and waist samples")


if __name__ == "__main__":
    export(Path(sys.argv[1]))
