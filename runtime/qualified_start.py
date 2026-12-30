"""Retain disabled test evidence separately from live operator authorization."""
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from bridge import HERE, require
from transport_timing import fixed_profile
from standing_window import settled


RECORD = HERE / "build/qualified.json"
FILES = ("xsoma/normal/report.json", "xsoma/delay/report.json",
         "rehearsal/can.json", "rehearsal/session.json", "transport.json")
CAPTURE = ("state.csv", "report.json", "geometry.json")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def validate(run, base):
    require([line for line in (run/"capture.log").read_text().splitlines()
             if line.startswith(str(base.parent.resolve()/"supine-"))] == [str(base.resolve())],
            "Capture does not match qualification")
    capture = read(base/"report.json")
    geo = read(base/"geometry.json")
    require(capture["capture_passed"] and capture["disabled_observed"] == 31
            and not capture["pose"]["motor_hard_exceptions"]
            and geo["passed"] == geo["samples"] == 401, "Incomplete qualification pose")
    for tag in ("normal", "delay"):
        x = read(run/"xsoma"/tag/"report.json")
        require(x["trial"] == tag and x["mode"] == "--poll-disabled" and x["passed"]
                and not x["power_authorized"] and x["attempts"] == 0 and x["disabled"] == 31
                and x["tx"]["passed"], "Incomplete disabled XSoma test")
    session = read(run/"rehearsal/session.json")
    can = read(run/"rehearsal/can.json")
    require(session["passed"] and not session["powered"] and session["ankle_geometry"]
            and session["stop"] == "disabled preview complete" and session["states"] == 601
            and can["passed"] and can["motor_enable_attempts"] == 0 and not can["errors"]
            and not can["deadline_misses"] and can["coherent_action_groups"] == 600
            and len(can["motors"]) == 31 and all(m["final_disabled"] and m["drive_fault"] is None
            for m in can["motors"].values()), "Incomplete disabled rehearsal")
    sim = read(run/"transport.json")
    traces = sim["traces"]
    require([t["source"] for t in traces] == ["rehearsal", "xsoma/normal"],
            "Expected both measured schedules")
    profile = fixed_profile(traces[0]["driver_upper_ns"])
    cases = sim["cases"]
    expected = [("first_send", None), ("last_receipt", None)]
    expected.extend(("fixed", ms) for ms in profile["fixed_ms"])
    require(sim["passed"] and sim["measured_passed"] and sim["fixed_passed"]
            and sim["fixed_profile"] == profile and len(traces[0]["driver_upper_ns"]) == 600
            and [(c["timing"], c["delay_ms"]) for c in cases] == expected
            and all(c["passed"] and c["reason"] == "Stable handoff"
                    and settled(c.get("standing_window")) for c in cases),
            "Incomplete handoff simulations")


def evidence(run, base, release):
    return dict(machine=digest(Path("/etc/machine-id")),
                runtime=digest(HERE/"build/rise.sha256"), release=digest(release/"SHA256SUMS"),
                run=str(run.resolve()), capture=str(base.resolve()),
                reports=[digest(run/f) for f in FILES], baseline=[digest(base/f) for f in CAPTURE])


def publish(run, base, release):
    validate(run, base)
    record = evidence(run, base, release)
    tmp = RECORD.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2)+"\n")
    tmp.replace(RECORD)


def verified(release):
    try:
        record = read(RECORD)
        run, base = Path(record["run"]), Path(record["capture"])
        require(record == evidence(run, base, release), "Qualification evidence changed")
        validate(run, base)
        return run, base
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        raise ValueError("Missing or mismatched qualification. Run --qualify.") from error


def same_pose(cfg, current, saved):
    # Match the launcher's 0.003 rad joint tolerance. Also bound orientation
    # drift using the angle between unit quaternions, including opposite signs.
    delta = np.max(abs(cfg.kin.joints(current[:31])-cfg.kin.joints(saved[:31])))
    q, ref = current[-4:], saved[-4:]
    return bool(delta <= .003 and abs(q @ ref) >=
                np.linalg.norm(q)*np.linalg.norm(ref)*np.cos(.003/2)
                and max(abs(np.linalg.norm(v)-1) for v in (q,ref)) < 1e-5)


def deadline(base):
    # The confirmation window belongs to this live capture, never the cached run.
    age = time.time()-(base/"report.json").stat().st_mtime
    require(0 <= age < 120, "Live pose expired. Restart --start.")
    return time.monotonic()+(120-age)
