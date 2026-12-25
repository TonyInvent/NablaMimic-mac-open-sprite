# OpenSprite Motion Controller v2

[English demo](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/download/opensprite-motion-v2/opensprite-motion-en.mp4) · [Download the v2 archive](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/download/opensprite-motion-v2/opensprite-motion-v2.tar.gz) · [Jetson 253 offline replay](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/blob/opensprite-motion-v2/docs/jetson-253.md) · [Checksums](../results/controller-v2/SHA256SUMS)

The v2 profile is for simulation. It leaves the robot description, velocity thresholds, angular limits, position margins and v1 release untouched. The requested torque caps are training inputs. They have not been qualified as physical motor ratings or as permissible loads on the wrist stops.

| Bilateral joint | v1 Kp / Kd | v2 Kp / Kd | v1 torque cap (N·m) | v2 torque cap (N·m) |
| --- | --- | --- | ---: | ---: |
| Shoulder yaw | 7 / 0.45 | 30 / 1.2 | 12.5 | 12.5 |
| Elbow | 7 / 0.45 | 30 / 1.2 | 12.5 | 12.5 |
| Wrist yaw | 7 / 1 | 10 / 0.5 | 1.5625 | 3 |
| Wrist pitch and roll | 7 / 0.4 | 10 / 0.5 | 0.03 | 3 |

In the v1 controller, the rise phase also multiplied the pitch and roll gains by 0.04609 and 0.1952. The v2 candidate uses the requested gains throughout the rise, with no such reduction. This is separate from target shaping, which retains the v1 blend, wrist target scale and three-degree pitch/roll margin. Motor saturation does not limit externally imposed torque.

## Selected offline build

The v2 package uses the Supine A decoder from NablaMimic update 1,000, XSoma Arm Swing iteration 1,000 and XMimic Pocket Funk Floor iteration 1,000. It includes the 350 reachable rise frames. Simulation and offline replay only. No motor output, no CAN connection and no Jetson hardware qualification.

Extract the v2 archive into a new directory. In that directory run the following with a prepared Python 3.10+ environment containing NumPy and ONNX Runtime CPU. Set `SPRITE_PYTHON` to its absolute path if necessary. Simulation also requires MuJoCo 3.17.0.

```bash
sha256sum -c SHA256SUMS
bash opensprite-motion.sh --replay
bash opensprite-motion.sh --sim
bash opensprite-motion.sh --endurance
```

The last two commands run a virtual Xbox and a simulated robot. Run `bash scripts/stage-motion-253.sh --v2` from the tagged source for a verified offline install. The default still stages v1. Keep the existing hardware protection settings.

### Training and selection

On the 48 GB M4 Pro MacBook Pro, the corrected 2,000-update NablaMimic run took **10 h 8 min 20 s**. The XSoma trainer reported 125.97 s wall time and the XMimic trainer reported 149.53 s. These times exclude the discarded actuator-only run and separate export, tuning and validation jobs.

The same set of 120 placements was used for the four untuned checkpoints. A pass requires the expected mode transitions, dance completion, walking and recovery, no detected self-penetration and no joint-speed threshold exceedance. Angle limits are reported separately.

| NablaMimic update | Completed sequence | Passed all sequence, collision and speed checks |
| ---: | ---: | ---: |
| 400 | 110/120 | 0/120 |
| 1,000 | 120/120 | 111/120 |
| 1,500 | 120/120 | 0/120 |
| 2,000 | 120/120 | 42/120 |

The selected update 1,000 adds smooth target corrections for palm placement, elbow clearance, hip and waist motion. During rising, yaw targets are bounded to their original ranges. The checkpoint and target adjustments are paired. The tested build retains the original URDF and measured joint angles.

### Validation and limits

Four development sets (480 starts) and two independent sets (240 starts) passed the full 70 s sequence. Each set cycled through friction and delay pairs of (1.0, 0 ms), (0.9, 4 ms) and (1.12, 8 ms). Maximum joint speed divided by the configured threshold was 0.964. The median measured forward speeds before and after the dance were 0.332 and 0.331 m/s. The 378 s endurance run completed two dances.

- All 720 runs kept supervisor wrist targets in range. At 500 Hz there was no measured wrist excursion after the first second. Passive settling left 301 starts already slightly outside at least one wrist limit, by up to 1.084°. Three additional initially in-range starts exceeded a wrist limit during the first second by at most 0.0097°.
- In the same starting pose as the v1 video, minimum left wrist roll changed from −43.60° to −29.25°. Left roll limit reaction fell from 1,490 ms to zero. The matched test uses seed 39126, index zero. The new video and packaged replay use seed 17732, index zero.
- **All 720 runs still had a joint excursion after entry.** The largest excursions were at ankle pitch, up to 2.1033°. The packaged demo reached 1.96° at the left ankle. The simulation success count does not imply physical safety or approval to widen limits. The original hardware angle checks remain essential.

The archive includes the selected batch and a summary of all six batches. The summary identifies the full source decoder. The bundle manifest maps it to the smaller decoder in this archive.

### Verify the release

The [720 trial records](../results/controller-v2/trials.jsonl) identify each run by seed and index. The [package report](../results/controller-v2/package-verification.json) includes the matched v1 ablation and replay timings. After extraction, the compact model reproduced all 120 records of the packaged batch exactly. One Mac replay had a single 43.96 ms inference against the 20 ms budget. Five subsequent isolated replays (17,500 ticks) had zero misses. Measure again on the Jetson.

## Reproduce on the training Mac

Use the [Mac setup](opensprite-mac.md) and the prepared sibling training environments. Start in a clean output directory. The trainer adapter changes named controls for one process before the simulator compiles. It checks the unmodified base fingerprint and every affected joint range. The v2 digest covers the base hash, overrides and dual-cap configuration.
The model must set both actuator forcerange and joint actuatorfrcrange. The adapter
checks both fields on all ten joints, then sends signed test commands through
MuJoCo forward dynamics at zero velocity and checks both actuator force and net joint
torque. All motor telemetry in the wrist report uses the torque after joint clamping.

The initial actuator-only experiment is excluded. Its compiled joints still limited wrist yaw to 1.5625 N·m and pitch/roll to 0.03 N·m. Discard its results for v2 selection. The corrected profile hash is `157750910aa8da7698b1b6818bd51efc48338a8db2302350ddda800cad14d2fa`.

```bash
mkdir -p runs/v2
.venv/bin/python -m sprite.v2 check
bash scripts/train-motion-v2.sh dance
.venv/bin/python -m sprite.export_v2 dance
bash scripts/train-motion-v2.sh walk
.venv/bin/python -m sprite.export_v2 walk
/usr/bin/caffeinate -i bash scripts/train-motion-v2.sh rise
```

Pocket Funk uses 1,000 iterations, seed 49 and 768 environments. XSoma uses 1,000 iterations with terrain mixing, arm swing and seed 50. NablaMimic uses the complete 40-clip, 441,120-frame bank, 2,048 environments, horizon 64 and a 2,000-update schedule. It writes EMA actors every 10 updates and full checkpoints every 20. Use `bash scripts/train-motion-v2.sh resume` only on an interrupted v2 run. Never resume these checkpoints through the v1 training entry point.

Use `bash scripts/evaluate-motion-v2.sh 1500` for a saved checkpoint or `bash scripts/check-motion-v2.sh` in a second terminal for the 400, 1000, 1500 and 2000 milestones. The candidate directory contains separate model pins, a MuJoCo plant, a 500 Hz wrist report and a 120-start sequence test. A successful nominal simulation produces a replay, left wrist traces and an endurance test. Sequence success and angle compliance are independent checks. Always inspect the wrist report, including failed trials. No command in this guide authorizes live operation.

If the milestone evaluator has not already exported update 1,000, run `.venv/bin/python -m sprite.rise_export 1000`. After exporting all three actors, reproduce the selected batches and package locally. The validation command uses fresh directories. The package checks replay, simulation and endurance again with the compact actor.

```bash
bash scripts/validate-motion-v2.sh
.venv/bin/python -m sprite.report_v2 > runs/v2/validation-summary.json
.venv/bin/python -m sprite.package_v2 runs/v2/v2-selected/17732 runs/v2/opensprite-motion-v2.tar.gz
.venv/bin/python -m sprite.motion_video --folder runs/v2/v2-selected/17732
```

## What happened at the wrist in the v1 video?

The model chain runs from the elbow through yaw and pitch to roll at the hand. Replay the featured start using the original local v1 bundle. The trace checks the simulated pose against every recorded control tick and decomposes constraint torques from the physics solver every 2 ms.

```bash
.venv/bin/python -m motion_controller.wrist_trace runs/controller/bundle runs/v2/roll.csv
.venv/bin/python -m motion_controller.wrist_audit runs/controller/bundle runs/v2/v1-wrist.json
.venv/bin/python -m sprite.wrist_ablation runs/controller/bundle
# Requires Matplotlib and the v2 matched batch.
python3 scripts/compare-motion-wrist.py
```

![Left wrist roll angle, actuator torque and joint stop torque from the same starting pose](../results/controller-v2/wrist-comparison.png)

The first lower-limit reaction on left roll appeared at 3.080 s. The policy requested −39.21° with a lower limit of −42.97°. At 3.300 s the floor contributed −1.423 N·m, the limit +1.359 N·m and the actuator +0.030 N·m. Positive torque points away from this stop. The motor opposed the stop on all 745 active samples. Pitch also carried load. Yaw had zero limit reaction in this recording. Across all 120 accepted starts, left yaw produced a limit reaction in nine trials.

The inspector projects floor and joint-limit rows separately using the constraint Jacobian transpose. The traces show generalized torque at the joint, not local bearing stress or the strength of the mechanical stop. The [MuJoCo constraint model](https://mujoco.readthedocs.io/en/stable/computation/index.html) permits finite violation. Check physical zero offsets, loaded joint angles and allowable loads independently before considering any changes to a hardware limit.
