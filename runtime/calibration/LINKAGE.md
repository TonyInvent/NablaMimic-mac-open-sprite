# Parallel ankle transmission

Each leg has two driven cranks, two rods and a common pitch/roll joint.
The [standalone regression](../README.md#test-the-ankles-offline) exercises
the production C++ functions using all 50 static measurements. The solver
uses radians internally and the extracted dimensions are in millimetres.

## Torque-mode preview

At 500 Hz the host computes the ankle torque from the measured state. The
MIT packet carries zero embedded gains and a zero velocity setpoint.
The four position fields mirror measured positions bounded to the soft
envelope. Validate the raw feedback against the hard limits before bounding
the fields. Never feed bounded fields into the linkage solver or policy.
The native transport checks the encoded position and torque separately.
The other 27 motors retain position preview checks.

In the replay audit, `projected_motor_rad` and `projected_motor_hard_rad`
describe the hypothetical motor positions implied by the joint target.
`bounded_motor_rad` checks the pre-encoding position preview.
The original build stopped at tick 233. The new candidate runs all 3,500
frames, including 26 projected soft excursions. Static supine testing also
exercises projections beyond hard travel. The raw feedback thresholds stay
active throughout. Neither test establishes the powered tracking margin.

## CAD extraction

[extract_freecad.py](extract_freecad.py) reads saved placements and connector
references from each leg's FCStd Document.xml and composes them using FreeCAD
1.1. It reads no GUI state and does not recompute or write any CAD document.
The assembly hashes and unrounded dimensions are in [geometry.json](geometry.json).
The two earlier snapshots agree with the December 11 assembly to within
0.000001 mm. The files use the same joint naming and neutral assembly.

Use the sole axes at the Pitch/Roll intersection as the local frame.
Joint006 and Joint008 define the axes. Joint015 and Joint010 define the
crank shafts. The spherical connectors on the rod-bearing side of
Joint018/019 and Joint013/014 define the ball centers. Each midpoint and
axis must agree with its separate link placement. The crank center is the
projection of the neutral tip onto its shaft.

| Side and drive | Center in mm | Neutral foot anchor in mm | Rod in mm |
| --- | --- | --- | ---: |
| Left A | (25.55, 0, 125) | (25.5, 20, −10) | 135 |
| Left B | (25.55, 0, 65) | (25.5, −20, −10) | 75 |
| Right A | (25.55, 0, 125) | (25.5, −20, −10) | 135 |
| Right B | (25.55, 0, 65) | (25.5, 20, −10) | 75 |

All cranks have radius 20 mm. The small Z component of each neutral arm
is retained in [the generated table](../native/ankle_geometry.hpp).
The sign-corrected measurements were used to identify A/B order and encoder
direction. The CAD dimensions were not fitted to the 50 samples. The comparison
therefore checks geometric consistency but is not a blind test of the conventions.

## Calculation

The [native linkage model](../native/ankle_linkage.inc) uses a foot rotation
Ry(Pitch) Rx(Roll) and crank rotations Rx(−u). For one rod let P be the
crank tip, A the foot anchor, L the rod length and d = P − A. The constraint
is F = (d·d − L²)/(2L). Solving the crank-circle intersection analytically
gives the motor angle on the neutral branch.

Given the two encoder angles, Newton iteration solves the two length equations
for joint pose q. The neutral Jacobian supplies the initial estimate. Each
step solves H Δq = F with rows Hᵢ = dᵢᵀ ∂Aᵢ/∂q / Lᵢ. D is diagonal with
Dᵢᵢ = dᵢᵀ ∂Pᵢ/∂uᵢ / Lᵢ. The transmission is G = D⁻¹H. Feedback velocities
use G⁻¹, virtual serial joint PD effort uses G⁻ᵀ, and the simulation maps
motor effort back with Gᵀ. The solver rejects singular, unreachable,
opposite-branch and nonconverging inputs. It never switches to a fitted
map at high Pitch. This is a rigid kinematic transmission with a serial
MuJoCo plant. Rod compliance, reflected inertia, backlash and physical
stop surfaces have not been identified.

## Reproduction

The checked-in geometry and [left](left_ankle.csv) and [right](right_ankle.csv)
measurements are sufficient for the standalone test. To independently check
the header against the original CAD files, use a Python environment with
FreeCAD 1.1 and point it to a directory containing both
`02-LEG-LEFT.FCStd` and `02-LEG-RIGHT.FCStd`. From the runtime directory run

```bash
python calibration/extract_freecad.py /path/to/assembly
```

Use `--compare` with earlier assembly directories for a cross-check.
Only use `--write` to regenerate the JSON and header. Review any changed
dimensions and source paths before committing the results.

After the [numerical build](../README.md#build-the-jetson-components), run
the following checks with the same Python environment and release directory.

```bash
"$SPRITE_PYTHON" -B tests/linkage_audit.py "$release" --out build/geometry
"$SPRITE_PYTHON" -B tests/linkage_policy.py "$release" --out build/geometry/policy.json
```

The calibration audit reports geometric errors, virtual work, derivative
agreement and combined motor-envelope violations independently. Its optional
`--trace` argument takes a recorded supervisor CSV. The policy audit compares
numerical frames with the release reference and checks the native PD packet
for projected soft excursions. These checks run without device access.
