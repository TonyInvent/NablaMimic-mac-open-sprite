# OpenSprite v2.1.1 with MacMimic Xbox Toe Clearance V1 on Jetson 253

The **parallel ankle controller** solves the linkage at **500 Hz** while the supervisor updates the 31 joint targets at **50 Hz**. The [standalone test](#test-the-ankles-offline) runs on a development machine with a C++17 compiler. It needs no robot, model weights, FreeCAD installation or Python environment.

MacMimic Xbox Toe Clearance V1 handles zero-command balance and Xbox walking, including both transfers back to balance. The XSoma transport still handles CAN FD and the motor calculations. The separate [v2.1.1 release](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/tag/opensprite-motion-v2.1.1) supplies the three ONNX models, reference controller and offline replay data.

## Stage MacMimic walking

From the repository root, use the extracted [v2.1.1 archive](../docs/jetson-253.md) as the base. Obtain the [walking model and contract](https://github.com/TonyInvent/MacMimic/tree/5d3fa0dffda6e9a7d476c321a08717caa68ccfcd/policies/opensprite-velocity-clearance-v1) at the pinned revision. See the upstream package for model provenance, evaluations and dataset terms. The generated bundle stays outside Git.

```bash
cd runtime
base=/path/to/extracted-v2.1.1
mac=/path/to/MacMimic
git -C "$mac" rev-parse HEAD  # 5d3fa0dffda6e9a7d476c321a08717caa68ccfcd
python3 stage_walk.py toe-v1 "$base" "$mac/policies/opensprite-velocity-clearance-v1" toe-v1
(cd toe-v1 && sha256sum -c SHA256SUMS)
```

The [builder](stage_walk.py) checks both packages, joint order, default pose, observation layout and action scaling. It requires an empty output directory. The resulting SHA256SUMS digest is `10912c96ecbc5c73853c6eff0ed746bbf76dcc9b3b92ef5bdf897404a1d537a3`. The Jetson launcher uses this local directory. The original release, top-level Python controller and demo retain XSoma.

| Policy | Input | ONNX SHA-256 |
| --- | --- | --- |
| Recovery 09 | 10 x 99 history, waist orientation, frame | `4395aa42e5bcae1a94ad404c09c5fa98cb1852b945cb3192d868f62cef7cde96` |
| MacMimic Xbox Toe Clearance V1 | 993 values including the current velocity command | `6ac73696520499aaaa27c309086c6bf57f687e32a0adf3527e0fdcbc033dcec4` |
| XMimic Pocket Funk | 10 x 105 history, frame | `f7462a086458bae7dc7dbc641070df074131371c1305b38379c4184732d27700` |

The [native loader](native/actors.hpp) reads MacMimic's output named `actions`. Each actor has its own history. Reversing a translation command brakes to zero before acceleration in the new direction. The shared v2.1.1 gains and effort settings remain in place, including differences from the standalone MacMimic shoulder yaw, elbow and wrist profile. The original recording supplies feedback for replay. The [replay check](replay.py) compares walking and transfer targets with the MacMimic Python reference and retains the release comparisons for rise and dance.

## Toe Clearance V1 validation

This integration starts from [the MacMimic walking branch](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/tree/e4bf28b28bd5f8c03003dec0299ea9493179f76c) and carries over the [Jetson settling and qualification changes](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/commit/484c0d7485d364a04359e418e6f3919db82ed427). The ONNX graph already applies its swing correction. The native actor stores all 31 final raw actions in walking history, exactly once per tick. The ankle Jacobian continues to map joint torques to the A/B motors at measured positions.

The [native test](tests/toe_v1_actor.cpp) checks previous-action history on every tick. The [comparison](tests/toe_v1_replay.py) verified 1,700 upstream frames on 253 with a maximum absolute action difference of 5.49e-6 or less. Run it after building the numerical libraries, using the same ONNX Runtime headers and library as the build.

```bash
inc=${SPRITE_ORT_INCLUDE:-"$HOME/open_sprite_runtime/build/policy_native_stage2/include"}
lib=$(readlink -f build/libonnxruntime.so.1)
g++ -std=c++17 -DNABLA_ANKLE_GEOMETRY -O3 -isystem "$inc" tests/toe_v1_actor.cpp "$lib" -Wl,-rpath,'$ORIGIN' -o build/toe_v1_actor
"$SPRITE_PYTHON" -B tests/toe_v1_replay.py toe-v1 "$mac/policies/opensprite-velocity-clearance-v1/clearance_replay.npz" build/toe_v1_actor
```

The integrated replay completed 3,500 frames. With the runtime support estimator and fixed transport delays of 0, 12 and 14 ms, [closed-loop MuJoCo](tests/landing_motion.py) completed rise, walking, 960 dance frames and walking again in all three cases. These tests do not measure toe clearance or contact forces on the robot.

## Toe Clearance V1 on OpenSprite

### Powered run oYE6vAqT

On 31 December 2026, Jetson 253 recorded **504.33 seconds of powered operation** with [runtime revision 8214b7b](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/commit/8214b7b75b2de17a8f188e4fd03e2b9b31f06fb7). Both the supervisor and CAN reports passed. The operator ended the run with the Xbox stop command in velocity mode. All 31 drives confirmed disable. The logs show zero drive faults, native errors or missed deadlines.

The deployed ONNX hashes matched the three models listed above. The session used MacMimic Xbox Toe Clearance V1 for walking and balance, with nonlinear parallel ankle geometry enabled. Each of the four ankle motors recorded 252,003 or 252,004 nominal sends over 25,200 action groups, consistent with the 500 Hz ankle loop and 50 Hz supervisor.

| Supervisor time | Recorded event |
| ---: | --- |
| 0.00 s | Recovery 09 started from the face-up pose |
| 9.48 s | Transfer to MacMimic balance began |
| 13.80 s | Velocity mode began |
| 159.26–178.46 s | First Pocket Funk dance, all 960 frames |
| 180.72 s | Returned to velocity mode |
| 301.88–321.08 s | Second Pocket Funk dance, all 960 frames |
| 323.28 s | Returned to velocity mode again |

Times use the recorded supervisor tick divided by 50 Hz. The controller issued nonzero translation or yaw commands for 15,982 ticks (319.64 s), including braking. The final 1,000 supervisor samples contain 176 nonzero forward-axis commands, confirming renewed walking input after the second dance. No Xbox samples were missing. Commands alone do not establish distance traveled, toe clearance or foot contact force.

**Timing.** The maximum interval from the oldest feedback sample to native target acceptance was **18.815 ms** against a 20 ms deadline. This interval excludes motor execution. The timing CSV retained only the final 626 rows, so the report uses the CAN summary's full-run maximum and omits a powered P99. Inference ran on CPUs 4 and 5 at SCHED_RR priority 1 with both frequency bounds set to 1.344 GHz. CAN ran on CPU 2 at SCHED_FIFO priority 50.

**Warnings.** CAN feedback exceeded the 0.8 N·m wrist rating in 16 episodes across the four wrist pitch and roll motors. Right wrist roll recorded the largest peak by magnitude at **−3.305 N·m**. Its maximum one-second and ten-second RMS readings were 1.383 and 0.461 N·m respectively. The fault manager recorded zero command limitations and zero motor-triggered stops. The IMU logged 24 clipped accelerometer samples, with a longest interval of 3.75 ms and a maximum sample gap of 1.25 ms.

The evidence comes from `active/session.json`, `active/can.json`, `active/supervisor.csv` and `active/can.json.timing.csv` under `rise-run-oYE6vAqT` on Jetson 253. The raw logs remain on the Jetson.

### Disabled qualification

The powered run referenced qualification `fSWwbTUc`, which passed with the Toe Clearance V1 package and nonlinear ankle solver. The following results come from that disabled test.

| Check | Result |
| --- | --- |
| Face-up geometry | 401 of 401 samples passed |
| Injected delay | Discarded the stale result after 60.03 ms |
| Rehearsal | 600 command groups, zero missed deadlines |
| Oldest feedback to final driver dispatch, upper bound | 13.58 ms P99, 16.16 ms maximum |
| Motor state | Zero enable attempts, 31 disabled readbacks |
| MuJoCo rise to balance | Stable handoff with both measured schedules and fixed delays of 0, 6 and 12 ms |

The earlier [MacMimic S49 branch](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/tree/v2.1.1-mac_mimic-walking) and the [XSoma Landing Phase revision](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/tree/484c0d7485d364a04359e418e6f3919db82ed427) remain available for comparison.

## Earlier S49 hardware test

The following run used the original S49 walking policy before Toe Clearance V1.

One powered session on Jetson 253 lasted 373.39 seconds. The controller entered velocity mode, processed the Xbox commands, played all 960 dance frames and returned to velocity mode. The operator ended the session. All 31 drives confirmed disabled. The CAN log recorded zero deadline misses and a maximum of 17.78 ms from oldest feedback to target acceptance. This timing excludes physical motor execution. The run did not measure ground contact forces.

## How each parallel ankle works

1. Read both motor angles and velocities. The [linkage solver](native/ankle_linkage.inc) uses Newton iteration on the two rod-length constraints to recover pitch and roll. It evaluates the Jacobian at that measured pose.
2. Write the joint angles as $q = (p,r)$ and motor angles as $u = (A,B)$. The transmission $G = \\partial u / \\partial q$ gives joint velocity $\\dot q = G^{-1} \\dot u$. The opposite direction, from joint pose to crank angles, uses the analytic circle intersection.
3. Compute the virtual serial joint PD torques from the policy targets and measured state. The [native mapping](native/ankle.hpp) requests $\\tau_u = G^{-T} \\tau_q$ from A and B. This preserves instantaneous mechanical power before actuator limits. The linkage conversion leaves the ONNX outputs unchanged.
4. Check the raw feedback and encode [torque-mode commands](native/pd_payload.inc) with zero embedded gains. The bounded position field in that packet stays separate from the feedback used by the solver. See the [preview rules](calibration/LINKAGE.md#torque-mode-preview).

| Side | Pitch, roll joint indices | A, B motor indices | Static sweep |
| --- | --- | --- | --- |
| Left | 4, 5 | 4, 5 | [25 poses](calibration/left_ankle.csv) |
| Right | 10, 11 | 12, 13 | [25 poses](calibration/right_ankle.csv) |

Indices are zero-based. The [FreeCAD extraction and derivation](calibration/LINKAGE.md) explain the linkage frames, signs, singularity checks and modeling assumptions. The [dimension report](calibration/geometry.json) and [generated C++ table](native/ankle_geometry.hpp) preserve the geometry used by the controller.

## Test the ankles offline

From the repository root on Linux or macOS run

```bash
cd runtime
mkdir -p build
c++ -std=c++17 -O2 -Wall -Wextra -pedantic tests/ankle_standalone.cpp -o build/ankle_standalone
./build/ankle_standalone
```

The [test](tests/ankle_standalone.cpp) selects the geometry implementation directly. It checks the complete 5 × 5 grid on each side, predicts motor positions from joint angles and reconstructs joint angles from the measured encoders. It also compares both Jacobian columns with finite differences, checks inverse velocity mapping and verifies virtual work.

| Side | Motor RMS | Motor peak | Joint RMS | Joint peak |
| --- | ---: | ---: | ---: | ---: |
| Left | 0.03295° | 0.10055° | 0.01985° | 0.05265° |
| Right | 0.02733° | 0.06278° | 0.01651° | 0.02944° |

RMS pools the two axes over 25 samples per side. Peak is the largest absolute single-axis error. The measurements established motor order and signs. Link dimensions came from CAD. Static accuracy does not establish tracking under load, backlash, contact forces or timing on a Jetson.

## Check the native transport offline

On Linux with Git, Bash, GNU coreutils, patch and g++, use a checkout of [XSoma](https://github.com/TonyInvent/xsoma-opensprite/tree/82aa769e9fe203b61a61291d9de898e53a4986eb/jetson/runtime/native/src) at commit `82aa769e9fe203b61a61291d9de898e53a4986eb`. From `runtime/` run

```bash
bash tests/build_transport_offline.sh /path/to/xsoma-opensprite/jetson/runtime/native/src
```

The [offline harness](tests/build_transport_offline.sh) creates a private build directory and uses [build_rise.sh](build_rise.sh) in qualification-only mode. The recipe checks the pinned XSoma files, applies [the session patch](native/xsoma-rise.patch) then [the ankle patch](native/ankle.patch), compiles the transport and runs [in-memory tests](tests/rise_transport.cpp) with both [test profiles](tests/fixtures). It never launches the CAN driver. The two fixtures reproduce the original build checks. The [reference hardware tables](hardware) serve a separate purpose in the model bridge.

## Build the Jetson components

Use a clean runtime directory and the extracted [v2.1.1 archive](../docs/jetson-253.md) containing `SHA256SUMS`. The lab build uses Python 3.10, NumPy, ONNX Runtime CPU 1.23.2 with matching C++ headers and shared library, and MuJoCo 3.17.0 for the simulation checks. Adjust `SPRITE_ORT_INCLUDE` and `SPRITE_ORT_LIBRARY` if installed outside the [build script defaults](build.sh).

```bash
# From runtime/ on a provisioned lab host
export NABLA_ANKLE_GEOMETRY=1
export SPRITE_PYTHON="$HOME/open_sprite_runtime/.venv/bin/python"
export PYTHONPATH="$PWD:$PWD/simdeps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NABLA_RISE_THREADS=2
release="$PWD/toe-v1"
bash build.sh "$release"
```

**Keep `NABLA_ANKLE_GEOMETRY=1` set for both builds.** The historical source default selects the cubic calibration. The [bridge](bridge.py) checks that the numerical libraries agree. The [linkage audits](calibration/LINKAGE.md#reproduction) run after the numerical build. On the provisioned Jetson, `bash build_rise.sh --qualification-only` also requires the pinned XSoma source and base profile under `$HOME/xsoma-opensprite/swing-1000-v2`. The separate powered geometry build requires explicit selection.

## Scope of the hardware launcher

[The launcher](start-motion.sh) checks the pinned manifest and delegates to [start-rise.sh](start-rise.sh) on Jetson 253. A fresh disabled qualification is required for the new model. The previous Landing Phase qualification cannot authorize a start. Its site dependencies include a verified build manifest, native binaries, a disabled probe, a session profile, a prior capture, the staged release, the CPU frequency lease service and the installed CAN FD and IMU setup. This source checkout does not provision those dependencies or carry a qualification approval.

| Mode | Scope |
| --- | --- |
| `--check` (default) | Offline replay with a prior capture |
| `--check-operator` | Xbox input check |
| `--qualify` | Disabled preflight with real sensors and zero-gain CAN traffic |
| `--start` | Can enable motors after preflight and operator confirmation |

The [powered session](rise_session.py) starts with Recovery 09 and transfers into MacMimic balance. A fresh Xbox Menu hold for two seconds followed by release confirms the request. Holding LB and RB together for one second requests disable. Center both sticks, release LT and press it again to arm walking. Release LT to brake. Hold A for two seconds at rest to play Pocket Funk. Re-arm LT after the dance. Loss of the controller during a dance leaves the sequence running and makes the gamepad stop unavailable.

The [standing detector](feedback_geometry.py) requires each modeled foot gap to be below 10 mm relative to an inferred floor, together with posture and motion checks. It has no direct measurement of foot load. All six wrist axes use Kp 8 and Kd 0.35. See the [fault manager](native/fault_manager.hpp) and [third-party notices](../THIRD_PARTY_NOTICES.md#jetson-runtime-sources).
