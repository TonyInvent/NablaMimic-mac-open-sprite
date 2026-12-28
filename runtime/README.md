# OpenSprite v2.1.1 on Jetson 253

The **parallel ankle controller** solves the linkage at **500 Hz** while the supervisor updates the 31 joint targets at **50 Hz**. The [standalone test](#test-the-ankles-offline) runs on a development machine with a C++17 compiler. It needs no robot, model weights, FreeCAD installation or Python environment.

This source snapshot covers the Jetson rise and stationary balance experiment with the 10 mm standing check. The separate [v2.1.1 release](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/tag/opensprite-motion-v2.1.1) supplies the three ONNX models, reference controller and offline replay data.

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
release=/path/to/extracted-v2.1.1
bash build.sh "$release"
```

**Keep `NABLA_ANKLE_GEOMETRY=1` set for both builds.** The historical source default selects the cubic calibration. The [bridge](bridge.py) checks that the numerical libraries agree. The [linkage audits](calibration/LINKAGE.md#reproduction) run after the numerical build. On the provisioned Jetson, `bash build_rise.sh --qualification-only` also requires the pinned XSoma source and base profile under `$HOME/xsoma-opensprite/swing-1000-v2`. The separate powered geometry build requires explicit selection.

## Scope of the hardware launcher

[The launcher](start-rise.sh) is specific to Jetson 253. Its site dependencies include a verified build manifest, native binaries, a disabled probe, a session profile, a prior capture, the staged release, the CPU frequency lease service and the installed CAN FD and IMU setup. This source checkout does not provision those dependencies or carry a qualification approval.

| Mode | Scope |
| --- | --- |
| `--check` (default) | Offline replay with a prior capture |
| `--check-operator` | Xbox input check |
| `--qualify` | Disabled preflight with real sensors and zero-gain CAN traffic |
| `--start` | Can enable motors after preflight and operator confirmation |

The [powered session](rise_session.py) runs Recovery 09, transfer and XSoma **zero-velocity balance**. A fresh Xbox Menu hold for two seconds followed by release confirms the request. Holding LB and RB together for one second requests disable. This session keeps the velocity command at zero and ignores walking and dance inputs. The full walking and Pocket Funk sequence is demonstrated in simulation.

The [standing detector](feedback_geometry.py) requires each modeled foot gap to be below 10 mm relative to an inferred floor, together with posture and motion checks. It has no direct measurement of foot load. All six wrist axes use Kp 8 and Kd 0.35. See the [fault manager](native/fault_manager.hpp) and [third-party notices](../THIRD_PARTY_NOTICES.md#jetson-runtime-sources).
