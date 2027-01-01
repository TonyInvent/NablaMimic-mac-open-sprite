# OpenSprite adaptive rise

[Three-way video](adaptive-rise.mp4) · [Download v2.2-rc1](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/tag/opensprite-motion-v2.2-rc1) · [Release checksums](SHA256SUMS) · [Validation](validation.json) · [Paired follow-up trials](repeat.jsonl)

**Offline candidate for the MacMimic Toe Clearance V1 stack.** Across two sets of backward disturbances, the adaptive model reached stationary balance in 355/360 simulations. Recovery 09 reached 283/360 and the previous fixed correction reached 344/360. These figures describe the synthetic test distribution. The physical success rate is unknown.

## Replay the published package offline

For Jetson 253, use a fresh checkout and the existing CPU environment at `~/open_sprite_runtime/.venv/bin/python`. On a Mac, set `SPRITE_PYTHON` to the absolute path of a Python 3.10+ interpreter with NumPy and ONNX Runtime installed.

```bash
(
  set -eu
  work=$(mktemp -d)
  git clone --depth 1 --branch opensprite-motion-v2.2-rc1 \
    https://github.com/TonyInvent/NablaMimic-mac-open-sprite.git "$work/source"
  cd "$work/source"
  bash scripts/stage-motion-253.sh --adaptive-rise
)
```

The script verifies the archive before extraction, checks every file and runs 3,500 recorded ticks in a fresh directory under `~/opensprite-motion/releases`. For a local archive, append `--archive /absolute/path/adaptive-rise-offline.tar.gz`. Expect `motor_io: false` and target error at most 0.005 rad. The Mac replay matched exactly. Report any missed 20 ms deadlines separately. The standalone `rise.onnx` asset matches the model in the bundle. Keep the native model pins, fault checks and powered installation unchanged.

## Which controller was tested?

On the fork, [main at 484c0d7](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/commit/484c0d7485d364a04359e418e6f3919db82ed427) uses XSoma Landing Phase. The later [Toe Clearance V1 branch at e7e83b7](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/blob/e7e83b778ed2dee1d7d4f084adf8cf6e97ab62cf/runtime/README.md) describes a 504.33-second powered run on Jetson 253 with Recovery 09 and two complete dances. Raw logs for that run remain on the Jetson. The powered result belongs to the original rise policy.

We verified the branch's exact staged package checksum before export. Every comparison here uses its MacMimic Toe Clearance V1 and XMimic Pocket Funk actors. The Python simulation supervisor, joint limits, compiled scene and actuator profile are byte-identical to the staged bundle. All six wrists retain Kp 8, Kd 0.35 and 3 N·m caps. The new rise model requires its own hardware qualification. The Jetson runtime still pins the original package.

## How the change works

The new ONNX graph keeps the Recovery 09 weights, raw action feedback and interface. Inputs are history [1,10,99], waist [1,3,3] and frame [1]. Outputs are action and ctrl [1,31]. Only the six hip, knee and ankle pitch position targets in ctrl can change.

1. A smooth preparatory movement starts at 4.22 s. It moves the legs into a better position before the hands unload. It does not wait for the first sign of a fall.
2. A linear predictor uses recent joint positions, joint speeds, gyro and projected gravity to estimate near-term backward motion relative to the feet. Training uses simulated trajectories. Inference needs no global position, contact flags, force sensors or disturbance labels. The score is a proxy and can also respond to forward disturbances.
3. A phase-specific threshold, bounded gain and tapered ten-sample history scale a second correction during hand release. The extra feedback affected 118/120 backward and 10/120 unperturbed cases in the first test. Both corrections vanish after tick 281 (5.62 s). The export checks that the combined change stays below 7.5° at every frame for any gain from zero to one.

The [angle file](angles-deg.json) gives the preparatory rows first, followed by the adaptive rows. Each row follows left hip, knee, ankle pitch, then right hip, knee, ankle pitch. The detector parameters are in `detector.npz`. The deployable graph contains both sets of parameters. No additional inference service is needed.

## Evaluation

| Matched MuJoCo scenarios | Recovery 09 | Previous fixed | Adaptive |
|---|---:|---:|---:|
| Backward disturbance, first 120 | 95 | 117 | 119 |
| Backward disturbance, next 240 | 188 | 227 | 236 |
| Pelvis over 20 cm behind feet during push-off, both sets | 74 | 14 | 3 |
| Speed flags during push-off, both sets | 113 | 48 | 16 |
| Wrist limit flags during push-off, both sets | 65 | 12 | 3 |
| Unperturbed randomized full sequences | 120/120 | 120/120 | 120/120 |
| Forward disturbance | 111/120 | 115/120 | 113/120 |

The first and second sets use distinct accepted face-up starts (seeds 79384 and 71591). Dynamics and impulses use seeds 7421 and 75483. Each policy gets the same placements and random inputs. We applied a backward root speed of 0.22–0.55 m/s and backward pitch rate of 0–0.8 rad/s at a sampled tick from 229 to 252. Trials vary delay, jitter, inertia, friction, mass and contact compliance. The model cannot read the impulse. Success requires entering velocity mode and 20 consecutive stationary upright samples at the check two seconds later. The pelvis metric uses the foot midpoint and instantaneous horizontal heading during 5.0–5.6 s. Speed and wrist flags are separate 50 Hz checks from ticks 210–320. A successful handoff can still have a flag.

**What helped most?** The new preparatory motion alone reached 234/240 in the second set. Feedback raised that to 236/240. The difference is small. The earlier feedback-only model reached 114/120 in the first set. Pilot records under `pilot/` describe that earlier experiment with the name adaptive and are excluded from the final comparison.

**Remaining risks.** The final model had five backward rise timeouts. In the [forward test](forward.jsonl) it activated feedback in 90/120 cases, had six speed flags and two wrist flags, and finished behind the fixed version. In [simulations restarted from the old hardware incident](restarts.jsonl), baseline and candidate both succeeded in 5/9 cases at 5.0 s and 0/9 at 5.2 and 5.4 s. These are sensitivity checks on one older trace. The gain is in preventing collapse. Late recovery remains unresolved.

**Other checks.** Both policies passed 120/120 [historical bus timing tests](schedules.jsonl) and 120/120 standard sequences with contact and speed checks. The largest joint excursion after entry in the standard candidate suite was 1.12°. Simulation uses serial joint dynamics and does not validate the physical ankle linkage, CAN execution, measured sensor noise or motor heating. A 378-second virtual Xbox run completed two dances. The extracted offline bundle matched all 3,500 replay targets exactly. The video shows selected trial 74 at quarter speed during push-off. The two left panels freeze at timeout.

## Rebuild and verify locally

Use the repository's prepared Mac training environment. The [v2.1.1 release](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/tag/opensprite-motion-v2.1.1) must be extracted at `runs/recovery/offline-wrists`. The local MacMimic checkout must contain the [pinned walking package](https://github.com/TonyInvent/MacMimic/tree/5d3fa0dffda6e9a7d476c321a08717caa68ccfcd/policies/opensprite-velocity-clearance-v1). Use a fresh output directory in a separate checkout. The builder checks the original package hashes and refuses to overwrite an existing candidate.

```bash
source .venv/bin/activate
mkdir -p runs/adapt
git show e7e83b778ed2dee1d7d4f084adf8cf6e97ab62cf:runtime/stage_walk.py >runs/adapt/stage_walk.py
python runs/adapt/stage_walk.py toe-v1 runs/recovery/offline-wrists "$HOME/mac_mimic/policies/opensprite-velocity-clearance-v1" runs/adapt/base
python scripts/export-adaptive.py
python scripts/export-adaptive.py --feedback-only
```

The export creates `runs/adapt/adaptive-rise-offline.tar.gz`. Its controller has no motor output. Unpack in a fresh directory, check the internal SHA256SUMS and run `bash opensprite-motion.sh --replay` using the prepared Python interpreter. The live package and protections are unchanged.

To repeat the paired tests, preserve the checked-in JSONL records elsewhere first. Evaluation opens new result files exclusively. The optional history test also needs the original v2 archive at `runs/v2/unpacked`.

```bash
python scripts/adaptive-eval.py new baseline fixed feedback adaptive
python scripts/adaptive-ablation.py
python scripts/adaptive-direction.py
python scripts/adaptive-history.py
```

## Training time

On the 48 GB M4 Pro MacBook Pro, the feedback search took about 76 seconds and the combined search took about 83 seconds, estimated from the run logs. These times exclude data collection, calibration, validation and the original policy training. Both searches reuse Recovery 09.

The training scripts use the [previous recovery placements](../controller-v2/recovery/README.md). The order is `adaptive-rise.py collect`, `adaptive-calibrate.py`, `adaptive-rise.py fit`, `adaptive-rise.py dev`, `adaptive-blend.py fit`, then `adaptive-blend.py dev`. The feedback-only model uses generation 10's mean from the first search. The combined model uses generation 14's mean from the second search, with its left-knee feedback coefficients reduced by 15% to satisfy the combined adjustment bound. The frozen files reproduce the exported model without running training again.
