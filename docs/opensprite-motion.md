# OpenSprite Motion Controller v1 for Jetson 253

For v2, use the [v2 guide](opensprite-motion-v2.md) and [Jetson 253 offline replay](jetson-253.md).

This build runs three ONNX policies with one 50 Hz supervisor. It provides recording replay, a closed-loop MuJoCo robot, Xbox input on Linux and a shadow interface for an estimator. It does not open CAN, enable motors, rewrite the lab runtime or install a boot service. A powered Jetson backend has not been integrated or qualified.

## Download the tested bundle

Start with the [Jetson 253 quickstart](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/blob/opensprite-motion-v1/docs/jetson-253.md).
The release archive includes all three actors. A source clone alone has no weights.
On the target, run the packaged launcher inside the newly staged directory.

## Entry points

Run from the extracted package directory. The launcher selects the project virtual environment or the prepared Jetson interpreter at `~/open_sprite_runtime/.venv/bin/python`. Set `SPRITE_PYTHON` to override it. Replay and shadow require Python 3.10+, NumPy and ONNX Runtime CPU. The simulated plant also needs the MuJoCo version in `bundle/manifest.json` (3.17.0). The MJB is a version-specific binary. Cross-machine compatibility needs a check on the board.

```bash
sha256sum -c SHA256SUMS
bash opensprite-motion.sh --replay
bash opensprite-motion.sh --sim
bash opensprite-motion.sh --endurance
bash opensprite-motion.sh --xbox --device /dev/input/js0
```

- Replay is the default. It verifies actor identities, reconstructs histories for 3,500 recorded ticks and checks mode, frame and joint target parity within 0.005 rad. Timings cover policy steps on this machine only.
- Simulation starts from a settled face-up pose and runs a scripted 70 s test. Add `--record FILE.npz` to save it. The endurance case tests reconnect and a second dance after 300 s. These finite tests do not define a session lifetime.
- Xbox mode drives the simulated robot in real time. It has no fixed duration. The terminal prints transitions. The Xbox adapter expects Jetson 253's axis profile, left X/Y on 0/1, yaw on 2 and LT on 5. It queries the kernel for the South (A), left and right bumper mappings. Verify the physical device and mapping locally. Release both bumpers before holding LB and RB together for 3 s to latch a simulation stop. Ctrl-C also ends the process.
- `--shadow` reads JSON Lines from standard input and emits predicted targets. `--shadow-xbox` replaces the input pad with the Linux joystick. Neither mode writes to the robot.

## Behavior

1. Run NablaMimic A from update 1,500 after the initial placement check. Start by blending from the actual pose. Confirm upright support for a second, then hold for three seconds. Require 20 stationary frames before transfer. Abort if the rise or standing check fails.
2. Enter XSoma Arm Swing 1000 with zero velocity. Reset the policy's own history and interpolate from the last applied joint targets for 50 ticks. Require another two seconds of zero-command operation and stable support before granting control.
3. Center the sticks, release LT, then press LT while centered to authorize walking. Left stick commands forward and lateral motion. Right X commands yaw. Releasing LT or disconnecting revokes permission and ramps the velocity request to zero. The walking policy stays active at zero speed. Reconnection requires a new authorization.
4. After stopping, hold A continuously for two seconds. Timing requires centered sticks, zero velocity request and stable double support for at least 20 ticks. A hold started during movement, button release, loss of support or disconnection cannot complete the gesture. Release A and try again. LT is not required for dancing.
5. Align the dance heading to the current pelvis yaw while preserving roll and pitch. Reset the XMimic history and play Pocket Funk Floor 1000 at indices 0 through 959. The entry uses a ten-tick blend. During playback the joystick cannot steer or queue a second dance. A loss of ordinary pad permission during this autonomous clip does not cancel it. Operator stop retains priority.
6. Reset XSoma history, blend back for 10 ticks and verify standing again. The previous walking request is discarded. Release A before requesting another dance.

The three actors share the OpenSprite v5 control profile and joint order. They use different inputs. NablaMimic receives a ten-by-99 history, waist rotation and frame. XSoma receives a 993-value vector with term-major histories and the current velocity command. XMimic receives a ten-by-105 history and frame. Raw outputs stay local to each policy. Target blending uses joint-space radians.

## Validation and deployment

The local Mac comparison used 120 distinct accepted placements (seed 39126) after 35 rejected candidates. It rotated through three simulation conditions with friction and target delay pairs of (1.0, 0 ms), (0.90, 4 ms) and (1.12, 8 ms). All 120 completed the 960 dance frames and walked before and after, with no detected self-contact or joint speed rating exceedance. The velocity request during the forward plateau was 0.342 m/s. Median forward speed over the final second was 0.332 m/s before and 0.330 m/s after the dance. The largest observed speed ratio was 0.932 and peak torque reached 26 N·m. These tests use exact simulation state and do not cover hardware timing, noisy state estimation, arbitrary initial poses or all joint angle excursions.

In a source checkout with the Mac training dependencies, build a fresh bundle, run the checks and package it. The build reads the update 1500 export in this checkout and both sibling training projects. The archive contains the three ONNX files, compact calibration and motion data for simulation, a validation trajectory, the compiled simulation plant, code and checksums. The training trees are not required for offline inference on the target.

The packager verifies the full rise export and keeps only lookup rows 103368 through 103717.
This covers the 50-tick entry blend, the remaining ticks before the rise timeout and the
frozen frame during the standing hold. Decoder weights and all 31 target channels stay
unchanged. The manifest records the original SHA-256 and the compact model has a separate
pinned SHA-256. Packaging checks the compact actors against the original recorded targets.

```bash
bash opensprite-motion.sh --build
bash opensprite-motion.sh --verify runs/controller/study.jsonl
.venv/bin/python -m pytest -q test_motion_controller.py
bash scripts/package-motion.sh
bash scripts/deploy-motion-253.sh "tony@${JETSON_HOST}"
```

Use a verified host with an existing SSH trust record. Deployment checks for tony-jetson on aarch64, stages a unique directory under ~/opensprite-motion/releases, verifies checksums and runs only offline parity. It leaves the current installation untouched. The lab's XSoma [Jetson guide](https://github.com/TonyInvent/xsoma-opensprite/tree/main/jetson) and XMimic [trial record](https://github.com/TonyInvent/xmimic-mac-open-sprite/blob/main/docs/opensprite.md#pocket-funk-hardware-trial) describe earlier individual trials.

## Shadow interface and remaining hardware work

Each line must carry sequential integer `seq` from zero, monotonic seconds `time`, boolean `healthy`, 31-element arrays `q` (rad), `dq` (rad/s), `applied` (the previous applied target in rad), local pelvis `gyro` (rad/s), 3-by-3 body-to-world rotations `root` and `waist`, booleans `supine`, `upright`, `stationary`, and signed geometry distances `hip_heel` and `hip_elbow` in meters. The distances refer to the right hip yaw geometry and the left foot or right elbow respectively. The optional Linux input mode replaces `pad`. Otherwise each record includes `pad` with normalized `axes` (forward, left, yaw), and booleans `lt`, `a`, `connected`, `stop`. Output includes sequence, mode, dance frame count and `preview_target` in radians before the simulated 500 Hz inner control. Do not send this preview to motors.

The existing Jetson controller does not supply this JSON interface. A native bridge must validate orientation and IMU alignment in supine startup, derive contact and body-motion estimates, compute kinematic clearances, translate the 500 Hz simulation feedback to the calibrated joint and ankle implementation, and own the sole motor command stream. The existing upright-only admission and time-limited test lifecycle do not handle floor rise or a persistent session. Keep independent stops, stale-feedback handling, current and torque protection, CAN timing checks and final drive-disable confirmation. The 100 ms input discontinuity check here is a secondary software guard. It cannot meet the role of the native 20 ms control deadline watchdog. Qualification of the integrated controller requires disabled tests, fault injection and supervised hardware trials.
