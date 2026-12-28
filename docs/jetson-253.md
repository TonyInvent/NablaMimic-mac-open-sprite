# Stage OpenSprite Motion Controller v2.1.1 on Jetson 253

[English video](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/download/opensprite-motion-v2.1.1/opensprite-motion-en.mp4) · [Architecture](../results/controller/architecture.svg) · [Release files](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/tag/opensprite-motion-v2.1.1) · [Wrist profile and validation](../results/controller-v2.1.1/README.md)

Use **`--v2.1.1`** explicitly. The historical options `--v2.1` and `--v2` both use 10/0.50. Omitting the flag preserves the [v1 installation procedure](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/blob/opensprite-motion-v1/docs/jetson-253.md).

This procedure tests CPU inference from recorded state. No robot, Xbox, training checkout, GPU or MuJoCo is required. The source tree and release archive serve different purposes. Use the tagged source for the installer and the archive for the trained models.

The v2.1.1 archive includes Recovery 09 and the unchanged v2 walking and dance policies. **All six wrist joints now use Kp 8 and Kd 0.35 with unchanged 3 N·m caps.** The expected SHA-256 of `bundle/rise.onnx` is `4395aa42e5bcae1a94ad404c09c5fa98cb1852b945cb3192d868f62cef7cde96`. Keep this test separate from the native controller and its model pins. Offline parity does not establish physical recovery.

The [Jetson hardware runtime](../runtime/README.md) uses the v2.1.1 wrist gains and a geometry-based parallel ankle transmission. It has separate build, profile and qualification requirements. This page covers only the offline archive. For a device-free check of the ankle solver, run the [50-pose regression](../runtime/README.md#test-the-ankles-offline).

## Give Codex this prompt at the lab

> On Jetson 253, verify the short hostname is tony-jetson and the architecture is aarch64. Stop on a mismatch. Use a fresh directory and clone https://github.com/TonyInvent/NablaMimic-mac-open-sprite.git at tag opensprite-motion-v2.1.1. Read docs/jetson-253.md. Use the existing Python environment at ~/open_sprite_runtime/.venv/bin/python and run bash scripts/stage-motion-253.sh --v2.1.1. Check the six wrist joints in bundle/profile.npz for Kp 8 and Kd 0.35 and verify the control profile hash in bundle/manifest.json. Report the gains, tag, commit, staged directory, checksums, Python and ONNX Runtime versions, ticks, maximum target error, policy timings, deadline misses and motor_io. Stop after offline replay. Do not use sudo, change the lab runtime, start services, open any device or enable motors. If a check fails, report the first error and stop.

## Run directly on the board

Use Bash, Git, curl, tar, sha256sum and Python 3.10+ with NumPy and ONNX Runtime CPU. The release uses ONNX opset 17 with IR versions 8 and 9. For another prepared environment set `SPRITE_PYTHON` to its absolute interpreter path. No packages are installed automatically.

```bash
(
  set -eu
  test "$(hostname -s)" = tony-jetson
  test "$(uname -m)" = aarch64
  work=$(mktemp -d "$HOME/opensprite-lab-XXXXXXXX")
  git clone --depth 1 --branch opensprite-motion-v2.1.1 \
    https://github.com/TonyInvent/NablaMimic-mac-open-sprite.git "$work/source"
  cd "$work/source"
  git rev-parse HEAD
  bash scripts/stage-motion-253.sh --v2.1.1
)
```

The installer verifies the archive against a pinned SHA-256 **before extraction**, then checks individual files and runs the offline replay. Each run creates a new directory in `~/opensprite-motion/releases`. The final line gives its path. The installer leaves existing installations and services alone. If the board cannot download release assets, transfer the [archive](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/download/opensprite-motion-v2.1.1/opensprite-motion-v2.1.1.tar.gz) separately and run `bash scripts/stage-motion-253.sh --v2.1.1 --archive /absolute/path/opensprite-motion-v2.1.1.tar.gz` from the same checkout.

## Read the result

Open `replay.json` inside the staged directory. Require a zero exit code, all checksums OK, `mode=offline`, `ticks=3500`, `max_target_error_rad <= 0.005` and `motor_io=false`. The replay also checks the mode sequence and all dance frame indices. Record the three latency values in milliseconds (median, p99, maximum) and `policy_over_20ms`. Investigate any misses before real-time testing. Timing covers policy inference and switching on recorded inputs. It excludes sensor transport and actuators.

- If Python imports fail, inspect the selected interpreter. Keep the lab environment unchanged.
- If a checksum fails, stop and obtain the matching release again. Keep the pinned hash.
- If replay diverges, retain the log, model manifest and runtime versions for comparison.
- To repeat parity, change into the staged directory and run `bash opensprite-motion.sh --replay`.

The expected `control_profile_sha256` in `bundle/manifest.json` is `2a47b90fc6aaf3f0f7fd2a59e7bd87b0d09dd818a08d52a39cb3d17132ee79bc`. From the staged directory, inspect the effective values without accessing devices.

```bash
"${SPRITE_PYTHON:-$HOME/open_sprite_runtime/.venv/bin/python}" - <<'PYTHON'
import json
import numpy as np
from pathlib import Path
m = json.loads(Path("bundle/manifest.json").read_text())
assert m["control_profile_sha256"] == "2a47b90fc6aaf3f0f7fd2a59e7bd87b0d09dd818a08d52a39cb3d17132ee79bc"
with np.load("bundle/profile.npz") as p:
    ids = [i for i, name in enumerate(p["joints"]) if "wrist" in name]
    assert len(ids) == 6
    np.testing.assert_allclose(p["kp"][ids], 8)
    np.testing.assert_allclose(p["kd"][ids], 0.35)
    for i in ids:
        print(p["joints"][i], p["kp"][i], p["kd"][i])
PYTHON
```

## Separate follow-up experiments

MuJoCo 3.17.0 is optional. If its compiled scene loads on the target, `bash opensprite-motion.sh --sim` tests a virtual Xbox and `bash opensprite-motion.sh --xbox --device /dev/input/js0` drives the simulated robot with a physical controller. The [operator guide](opensprite-motion.md) covers the LT gesture, stationary A hold, stopping and shadow input.

The integrated system has been tested on a Mac in MuJoCo. Jetson timing, the physical gamepad mapping, live state estimation, the motor bridge, watchdog and hardware fault response still require lab validation. There is no powered mode in this release.
