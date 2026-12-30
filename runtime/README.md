# OpenSprite v2.1.1 on Jetson 253

The **parallel ankle controller** solves the linkage at **500 Hz** while the supervisor updates the 31 joint targets at **50 Hz**. The [standalone test](#test-the-ankles-offline) runs on a development machine with a C++17 compiler. It needs no robot, model weights, FreeCAD installation or Python environment.

## XSoma Landing Phase

On OpenSprite, the operator reports that **Landing Phase resolved the hard foot strikes** observed with the earlier walking policy. The robot did not record calibrated foot contact forces. For numerical peak-force comparisons, see the [XSoma simulation study](https://github.com/TonyInvent/xsoma-opensprite/tree/d6b05b241072d995776f9a6867ff3b62e53581de/results/opensprite/landing-phase). Use Landing Phase as the walking baseline for the next training comparison.

The [staging script](stage_walk.py) replaces the walking actor in a fresh copy of the [v2.1.1 release](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/tag/opensprite-motion-v2.1.1). It preserves Recovery 09, XMimic Pocket Funk and the shared v2.1.1 actuator profile. The [MacMimic walking branch](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/tree/v2.1.1-mac_mimic-walking) remains available for comparison.

| Jetson role | Model | SHA-256 |
| --- | --- | --- |
| Rise | Recovery 09 | `4395aa42e5bcae1a94ad404c09c5fa98cb1852b945cb3192d868f62cef7cde96` |
| Balance and Xbox walking | XSoma Landing Phase force80-100-80 | `672817421174597a970d75cedb7cdfbc2f629e90037b0f12e6ce77c957b96f83` |
| Dance | XMimic Pocket Funk | `f7462a086458bae7dc7dbc641070df074131371c1305b38379c4184732d27700` |

The walking actor takes 993 inputs and returns 31 actions every 20 ms. The dance actor uses its own 1,050-value history. The walking contract differs from the shared runtime profile in shoulder yaw, elbow and wrist gains and wrist effort limits. Staging checks the model and contract hashes, joint order, observation layout, action scale and offsets. The [bridge](bridge.py) requires the nonlinear ankle solver for Landing Phase.

### Hardware and replay checks

Jetson 253 disabled qualification `cUrYqgjN` passed all 401 pose checks, normal XSoma operation and delay injection. The rehearsal recorded 600 command groups, zero missed deadlines, zero enable attempts and 31 disabled readbacks. The upper bound from oldest feedback to final driver dispatch was **14.55 ms P99** and **15.49 ms maximum**. Both measured schedules and fixed delays of 0, 6, 12 and 14 ms reached stable handoff in MuJoCo. These checks cover transport and simulated handoff. They do not measure landing forces.

The [integrated replay](tests/motion_session.py) used 700 recorded frames and 2,800 release frames, including all 960 dance frames and LT rearming. The [rise regression](tests/rise_settling.py) matched 597 earlier targets exactly and continued through the old stop at 11.94 s. Synthetic inputs tested delayed rearming. MuJoCo checked delayed settling and loss of support in both phases. The recorded traces and machine-specific qualification stay on the Jetson.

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

Use a clean runtime directory and the extracted [v2.1.1 archive](../docs/jetson-253.md) containing `SHA256SUMS`. Obtain `policy.onnx` and `contract.json` from the [pinned XSoma actor directory](https://github.com/TonyInvent/xsoma-opensprite/tree/d6b05b241072d995776f9a6867ff3b62e53581de/results/opensprite/landing-phase/actor). The lab build uses Python 3.10, NumPy, ONNX Runtime CPU 1.23.2 with matching C++ headers and shared library, and MuJoCo 3.17.0 for the simulation checks. Adjust `SPRITE_ORT_INCLUDE` and `SPRITE_ORT_LIBRARY` if installed outside the [build script defaults](build.sh).

```bash
# From runtime/ on a provisioned lab host
export NABLA_ANKLE_GEOMETRY=1
export SPRITE_PYTHON="$HOME/open_sprite_runtime/.venv/bin/python"
export PYTHONPATH="$PWD:$PWD/simdeps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NABLA_RISE_THREADS=2
base=/path/to/extracted-v2.1.1
actor=/path/to/xsoma-opensprite/results/opensprite/landing-phase/actor
"$SPRITE_PYTHON" -B stage_walk.py landing-phase "$base" "$actor" landing-phase
echo "6bbe85ede07da3af42af3709528436315b96343178b1fd4c416baf4e6cfb0a1a  landing-phase/SHA256SUMS" | sha256sum -c -
bash build.sh "$PWD/landing-phase"
```

**Keep `NABLA_ANKLE_GEOMETRY=1` set for both builds.** The historical source default selects the cubic calibration. The [bridge](bridge.py) checks that the numerical libraries agree. The [linkage audits](calibration/LINKAGE.md#reproduction) run after the numerical build. On the provisioned Jetson, `bash build_rise.sh --qualification-only` also requires the pinned XSoma source and base profile under `$HOME/xsoma-opensprite/swing-1000-v2`. The separate powered geometry build requires explicit selection.

## Scope of the hardware launcher

The [site launcher](start-motion.sh) checks the pinned Jetson 253 build manifest before delegating to [start-rise.sh](start-rise.sh). This repository copy resolves the installation relative to the script so a checkout cannot silently redirect to an existing lab deployment. Site dependencies include native binaries, a disabled probe, a session profile, a prior capture, the staged release, the CPU frequency lease service and the installed CAN FD and IMU setup. This source checkout does not provision those dependencies or carry a qualification approval.

| Mode | Scope |
| --- | --- |
| `--check` (default) | Offline replay with a prior capture |
| `--check-operator` | Xbox input check |
| `--qualify` | Disabled preflight with real sensors and zero-gain CAN traffic |
| `--start` | Can enable motors after preflight and operator confirmation |

The [session](rise_session.py) saves a successful disabled qualification locally. A fresh start verifies the evidence, current pose, IMU, Xbox and disabled drives. A changed supervisor requires a new qualification. Powered testing uses a battery, overhead fall restraint, a clear area and a tested external cutoff. The terminal request and a fresh two-second Xbox Menu hold and release are both required. Holding LB and RB together for one second requests disable.

The [supervisor](native/controller.cpp) still requires confirmed upright support within 12 s of starting Recovery 09. It continues evaluating the rise policy for at least three seconds after confirmation. It needs 20 consecutive upright, stationary samples before blending into XSoma. After rising or dancing, the controller can continue balancing at zero requested velocity while upright and healthy. Walking stays disarmed during settling. Loss-of-support checks remain active.

Center the sticks with LT released, then press LT to arm walking. Use the left stick to move and the right stick to turn. Translation reversals brake through zero. Releasing LT or losing the link requests braking during walking. Hold A for two seconds at rest to play Pocket Funk once. Link loss does not cancel an active dance. Release LT and rearm with centered sticks after settling.

The [standing detector](feedback_geometry.py) requires each modeled foot gap to be below 10 mm relative to an inferred floor, together with posture and motion checks. It has no direct measurement of foot load. All six wrist axes use Kp 8 and Kd 0.35. See the [fault manager](native/fault_manager.hpp) and [third-party notices](../THIRD_PARTY_NOTICES.md#jetson-runtime-sources).
