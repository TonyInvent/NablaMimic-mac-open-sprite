# Stage OpenSprite Motion Controller v2.1 on Jetson 253

[English video](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/download/opensprite-motion-v2.1/opensprite-motion-en.mp4) · [Architecture](../results/controller/architecture.svg) · [Release files](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/tag/opensprite-motion-v2.1) · [Recovery 09 results](../results/controller-v2/recovery/README.md)

Use **`--v2.1`** explicitly. Use `--v2` for the original v2 archive. Omitting the flag preserves the [v1 installation procedure](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/blob/opensprite-motion-v1/docs/jetson-253.md).

This procedure tests CPU inference from recorded state. No robot, Xbox, training checkout, GPU or MuJoCo is required. The source tree and release archive serve different purposes. Use the tagged source for the installer and the archive for the trained models.

The v2.1 archive includes Recovery 09 and the unchanged v2 walking and dance policies. All six wrists retain Kp 10 and Kd 0.50. The expected SHA-256 of `bundle/rise.onnx` is `4395aa42e5bcae1a94ad404c09c5fa98cb1852b945cb3192d868f62cef7cde96`. Keep this test separate from the native controller and its model pins. Offline parity does not establish physical recovery.

## Give Codex this prompt at the lab

> On Jetson 253, verify the short hostname is tony-jetson and the architecture is aarch64. Stop on a mismatch. Use a fresh directory and clone https://github.com/TonyInvent/NablaMimic-mac-open-sprite.git at tag opensprite-motion-v2.1. Read docs/jetson-253.md. Use the existing Python environment at ~/open_sprite_runtime/.venv/bin/python and run bash scripts/stage-motion-253.sh --v2.1. Report the tag, commit, staged directory, checksums, Python and ONNX Runtime versions, ticks, maximum target error, policy timings, deadline misses and motor_io. Stop after offline replay. Do not use sudo, change the lab runtime, start services, open any device or enable motors. If a check fails, report the first error and stop.

## Run directly on the board

Use Bash, Git, curl, tar, sha256sum and Python 3.10+ with NumPy and ONNX Runtime CPU. The release uses ONNX opset 17 with IR versions 8 and 9. For another prepared environment set `SPRITE_PYTHON` to its absolute interpreter path. No packages are installed automatically.

```bash
(
  set -eu
  test "$(hostname -s)" = tony-jetson
  test "$(uname -m)" = aarch64
  work=$(mktemp -d "$HOME/opensprite-lab-XXXXXXXX")
  git clone --depth 1 --branch opensprite-motion-v2.1 \
    https://github.com/TonyInvent/NablaMimic-mac-open-sprite.git "$work/source"
  cd "$work/source"
  git rev-parse HEAD
  bash scripts/stage-motion-253.sh --v2.1
)
```

The installer verifies the archive against a pinned SHA-256 **before extraction**, then checks individual files and runs the offline replay. Each run creates a new directory in `~/opensprite-motion/releases`. The final line gives its path. The installer leaves existing installations and services alone. If the board cannot download release assets, transfer the [archive](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/download/opensprite-motion-v2.1/opensprite-motion-v2.1.tar.gz) separately and run `bash scripts/stage-motion-253.sh --v2.1 --archive /absolute/path/opensprite-motion-v2.1.tar.gz` from the same checkout.

## Read the result

Open `replay.json` inside the staged directory. Require a zero exit code, all checksums OK, `mode=offline`, `ticks=3500`, `max_target_error_rad <= 0.005` and `motor_io=false`. The replay also checks the mode sequence and all dance frame indices. Record the three latency values in milliseconds (median, p99, maximum) and `policy_over_20ms`. Investigate any misses before real-time testing. Timing covers policy inference and switching on recorded inputs. It excludes sensor transport and actuators.

- If Python imports fail, inspect the selected interpreter. Keep the lab environment unchanged.
- If a checksum fails, stop and obtain the matching release again. Keep the pinned hash.
- If replay diverges, retain the log, model manifest and runtime versions for comparison.
- To repeat parity, change into the staged directory and run `bash opensprite-motion.sh --replay`.

## Separate follow-up experiments

MuJoCo 3.17.0 is optional. If its compiled scene loads on the target, `bash opensprite-motion.sh --sim` tests a virtual Xbox and `bash opensprite-motion.sh --xbox --device /dev/input/js0` drives the simulated robot with a physical controller. The [operator guide](opensprite-motion.md) covers the LT gesture, stationary A hold, stopping and shadow input.

The integrated system has been tested on a Mac in MuJoCo. Jetson timing, the physical gamepad mapping, live state estimation, the motor bridge, watchdog and hardware fault response still require lab validation. There is no powered mode in this release.
