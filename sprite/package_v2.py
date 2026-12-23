"""Package a validated simulation candidate with a compact, pinned rise decoder."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

import numpy as np

from motion_controller.compact import compact, COUNT, START
from .v2 import DIGEST, ROOT
from .rise_adjust import UPDATE_1000
from .report_v2 import summarize


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def package(source, dest):
    bundle = source / "bundle"
    manifest = json.loads((bundle / "manifest.json").read_text())
    if (
        manifest["control_profile_sha256"] != DIGEST
        or manifest["rise_update"] != 1000
        or manifest["adjustment"] != list(UPDATE_1000)
    ):
        raise ValueError("Unexpected model configuration")
    if json.loads((source / "endurance.json").read_text())["dance"] != 1920:
        raise ValueError("Missing two-dance run")
    verified = (source / "verify.log").read_text().splitlines()
    if not verified or verified[-1] != "120 / 120 passed":
        raise ValueError("Candidate has unresolved simulation failures")
    report = summarize(source.parent)
    if report["passed"] != 720 or report["actors"] != manifest["actors"]:
        raise ValueError("Missing validation or mismatched policy set")
    with tempfile.TemporaryDirectory() as temp:
        build = Path(temp)
        runtime = build / "motion_controller"
        runtime.mkdir()
        for file in (source / "motion_controller").glob("*.py"):
            if file.name != "candidate_pins.py":
                shutil.copy(file, runtime)
        for name in (
            "LICENSE",
            "NOTICE",
            "THIRD_PARTY_NOTICES.md",
            "opensprite-motion.sh",
            "docs/opensprite-motion-v2.md",
        ):
            shutil.copy(ROOT / name, build)
        for name in ("simulation.json", "endurance.json", "trials.jsonl", "wrists.json"):
            shutil.copy(source / name, build)
        (build / "validation-summary.json").write_text(json.dumps(report, indent=2) + "\n")
        out = build / "bundle"
        out.mkdir()
        for name in ("scene.mjb", "velocity.onnx", "dance.onnx", "starts.npy", "replay.npz"):
            shutil.copy(bundle / name, out)
        with np.load(bundle / "profile.npz") as data:
            profile = dict(data)
        if int(profile["entry"]) != START:
            raise ValueError("Unexpected rise entry")
        np.savez(out / "profile.npz", **{**profile, "entry": 0})
        manifest["hashes"]["profile.npz"] = sha(out / "profile.npz")
        actors = manifest["actors"]
        compact(bundle / "rise.onnx", out / "rise.onnx", actors["rise.onnx"])
        manifest["rise_source"] = dict(sha256=actors["rise.onnx"], start=START, rows=COUNT)
        actors["rise.onnx"] = sha(out / "rise.onnx")
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (runtime / "candidate_pins.py").write_text(f"ACTORS = {actors!r}\nPROFILE = {DIGEST!r}\n")
        for mode in ("replay", "sim", "endurance"):
            subprocess.run(
                [sys.executable, "-B", "-m", "motion_controller.cli", "bundle", mode],
                cwd=build,
                check=True,
            )
        files = sorted(f.relative_to(build) for f in build.rglob("*") if f.is_file())
        (build / "SHA256SUMS").write_text("".join(f"{sha(build/f)}  {f}\n" for f in files))
        with tarfile.open(dest, "x:gz") as archive:
            for f in files + [Path("SHA256SUMS")]:
                archive.add(build / f, arcname=str(f))
    print(sha(dest), dest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("dest", type=Path)
    package(**vars(ap.parse_args()))
