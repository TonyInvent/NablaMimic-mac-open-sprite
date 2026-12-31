"""Build a separate walking release from two pinned packages."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

BASE = "7ab3f8ac56120ff1676f7edbd73825f53607e8cf27a9a22ace9262ef95a055bd"
XSOMA = "eaa9c5e0578b2da2565a95b50b71f60ae47b9e16e1ac9853158443d0388571b5"
MAC = "2ab5220171e9119028194ce6f0e0700beecfa87deb1af0d8b882340a3ae2de34"
MAC_CONTRACT = "2dd29d4a77a49063d6b7ac1b0f05b97161a5e92abef12ac7c340e3cac4eaa70b"
TOE = "6ac73696520499aaaa27c309086c6bf57f687e32a0adf3527e0fdcbc033dcec4"
TOE_CONTRACT = "1452bd47402b79334a89e25da6ed360a62ad886a8c9e336f58c21cfe9c52eb37"
LANDING = "672817421174597a970d75cedb7cdfbc2f629e90037b0f12e6ce77c957b96f83"
LANDING_CONTRACT = "2869681c24a948d65ca114860642e61fab2e6ac7a923e4402638d5448e7c0196"
PROFILES = {
    "toe-v1": (TOE, TOE_CONTRACT, "MacMimic Xbox Toe Clearance V1", "mac_contract.json"),
    "landing-phase": (LANDING, LANDING_CONTRACT, "XSoma Landing Phase force80-100-80", "landing_contract.json"),
    "mac-mimic": (MAC, MAC_CONTRACT, "MacMimic rl_s49 100000", "mac_contract.json"),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verified(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"Checksum mismatch for {path}")
    return data


def replace_once(data, old, new):
    if data.count(old) != 1:
        raise ValueError(f"Expected a single occurrence of {old!r}")
    return data.replace(old, new)


def stage(base, package, out, *, actor):
    model, contract, label, filename = PROFILES[actor]
    sums = verified(base / "SHA256SUMS", BASE)
    files = {}
    for line in sums.decode().splitlines():
        sha, name = line.split()
        files[name] = verified(base / name, sha)
    files["bundle/velocity.onnx"] = verified(package / "policy.onnx", model)
    files["bundle/" + filename] = verified(package / "contract.json", contract)
    c = json.loads(files["bundle/" + filename])
    with np.load(base / "bundle/profile.npz", allow_pickle=False) as p:
        if not (c["policy_onnx_sha256"] == model and c["joint_names"] == p["joints"].tolist()
                and np.array_equal(c["default_joint_pos"], p["q0"].astype("f"))
                and np.array_equal(c["action_offset"], p["q0"].astype("f"))
                and c["action_scale"] == [.25]*31 and c["policy_dt"] == .02
                and c["command_layout"] == ["vx", "vy", "yaw_rate"]
                and c["actor_observation_dim"] == 993 and c["action_dim"] == 31
                and c["history_order"] == "term_major_oldest_to_newest"
                and c["observation_order"] == ["joint_pos_relative", "joint_vel",
                    "previous_raw_action", "root_local_gyro", "projected_gravity", "velocity_commands"]):
            raise ValueError("Incompatible walking contract")
    for name in ("motion_controller/candidate_pins.py", "bundle/manifest.json"):
        files[name] = replace_once(files[name], XSOMA.encode(), model.encode())
    if actor == "toe-v1" and (c["base_policy_sha256"] != MAC or c["policy_variant"] != "forward_toe_clearance_v1"):
        raise ValueError("Expected the S49 Toe Clearance V1 export")
    if actor in ("mac-mimic", "toe-v1"):
        name = "motion_controller/core.py"
        files[name] = replace_once(files[name], b'walk.run(["action"]', b'walk.run(["actions"]')
    files["bundle/walking.json"] = (json.dumps(dict(
        actor=label, base_sha256=BASE, contract_sha256=contract,
        onnx_sha256=model, profile="v2.1.1", replay_source="v2.1.1 XSoma feedback only",
        hardware_qualified=False), indent=2)+"\n").encode()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Select an empty candidate directory")
    for name, data in files.items():
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    checks = "".join(f"{digest(data)}  {name}\n" for name, data in sorted(files.items())).encode()
    (out / "SHA256SUMS").write_bytes(checks)
    print(digest(checks), out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", choices=PROFILES)
    for key in ("base", "package", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    stage(args.base, args.package, args.out, actor=args.actor)
