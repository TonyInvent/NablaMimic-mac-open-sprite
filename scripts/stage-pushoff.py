"""Create a new offline Landing Phase replay with the push-off adjustment."""

import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tarfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
api = runpy.run_path(str(ROOT / "scripts/rise-pushoff.py"))
STUDY = ROOT / "results/rise-pushoff"
source = api["BASE"]
out = api["OUT"] / "candidate"
LANDING = "6bbe85ede07da3af42af3709528436315b96343178b1fd4c416baf4e6cfb0a1a"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    sums = source / "SHA256SUMS"
    if sha(sums) != LANDING:
        raise ValueError("Expected the pinned v2.1.1 Landing Phase stack")
    out.mkdir()
    for line in sums.read_text().splitlines():
        digest, name = line.split()
        if sha(source / name) != digest:
            raise ValueError(name)
        (out / name).parent.mkdir(exist_ok=True, parents=True)
        if name not in ("summary.json", "README.md", "bundle/replay.npz"):
            shutil.copyfile(source / name, out / name)
    b = out / "bundle"
    with np.load(b / "profile.npz") as z:
        p = dict(z)
    degrees = json.loads((STUDY / "angles-deg.json").read_text())
    add = api["correction"](degrees)
    assert np.isfinite(add).all() and abs(add).max() < np.deg2rad(5.1)
    assert not add[:211].any() and not add[282:].any()
    p["delta"] += add
    np.savez(b / "profile.npz", **p)
    with np.load(source / "bundle/profile.npz") as original:
        for field in p:
            if field != "delta":
                np.testing.assert_array_equal(original[field], p[field])
    meta = json.loads((b / "manifest.json").read_text())
    meta["hashes"]["profile.npz"] = sha(b / "profile.npz")
    meta["pushoff"] = dict(parent=LANDING, angles_deg=degrees, hardware_qualified=False)
    (b / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    walk = json.loads((b / "walking.json").read_text())
    walk["replay_source"] = "MuJoCo push-off candidate with XSoma Landing Phase"
    (b / "walking.json").write_text(json.dumps(walk, indent=2) + "\n")
    (out / "README.md").write_text(
        "# Push-off candidate for offline testing\n\n"
        "Run `bash opensprite-motion.sh --replay` with the v2.1.1 Python environment. "
        "Use `--sim` with MuJoCo 3.17.0. The live Jetson controller has separate "
        "qualification requirements. This research bundle has no motor interface.\n"
    )
    for cmd in [["sim", "--record", "bundle/replay.npz"], ["replay"]]:
        subprocess.run(
            [sys.executable, "-B", "-m", "motion_controller.cli", "bundle", *cmd],
            cwd=out,
            check=True,
        )
    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "SHA256SUMS").write_text(
        "".join(f"{sha(p)}  {p.relative_to(out)}\n" for p in files)
    )
    with tarfile.open(out.parent / "pushoff-offline.tar.gz", "w:gz") as archive:
        for p in files + [out / "SHA256SUMS"]:
            archive.add(p, arcname=str(p.relative_to(out)))


if __name__ == "__main__":
    build()
