# OpenSprite from supine to dance in MuJoCo

This controller uses the existing LAFAN1 update 1500 ONNX policy. It changes joint targets and feedback during simulation. It leaves the network, motor force limits, collision filters, joint ranges and geometry unchanged. No hardware interface or boot service is involved.

## Replay on a Mac

Use the environment and local dependencies in [OpenSprite on Apple silicon](opensprite-mac.md). Run these commands from the repository root. The export directory must contain the matching `contract.json`, `actor.onnx` and `reference.npz`.

```sh
python -m sprite.rise runs/lafan40/eval_001500/onnx runs/rise/nominal
python -m sprite.rise_video runs/rise/nominal
python -m pytest -q test_rise.py
```

The first command simulates 100 starts and saves `starts.npy`, `trials.json` and `demo.npz`. The second renders `OpenSprite-A.mp4` at 50 fps using the macOS renderer, fonts and FFmpeg installation used by the other OpenSprite demos. Add `--preview` for a contact sheet. The video uses placement 27, counting from zero, from the original A/B/C comparison. A batch with fewer than 28 starts uses its last placement.

Use a separate output directory for each run. Add `--previous` to the first command for the previous tuned A controller. Use `--baseline` for the earlier unadjusted reference entry. Use `--wrist-only` to enable the wrist and waist changes without the last dance refinement. These options preserve the standing checks and dance handoff.

## Sequence and checks

1. Sample yaw and limb posture and allow 1.5 seconds of passive settling. Start at rest on a flat floor. Accept face-up placements with a torso tilt of at most 15 degrees, ground contact and no initial self-penetration. Require at least 16 cm lateral clearance from the torso centerline on each side for wrists and elbows and 7.5 cm for each ankle. Record rejected placements separately.
2. Align observed heading with global reference row 103368 in `fallAndGetUp2_subject2`. Blend from the initial joint positions for one second. Run the actor every 20 ms and the feedback loop every 2 ms. Retain each actuator's original effort bound and cap larger actuators at 26 N·m.
3. Within eight seconds, require a full second with pelvis height above 38 cm, pelvis up-axis vertical component above 0.90, and at least one foot touching the ground with no other ground contacts. Freeze the reference index and continue closed-loop control for another three seconds. Check standing throughout the hold and handoff.
4. Recompute the heading transform and blend the last standing target toward the dance policy output over 1.2 seconds. Follow 750 steps of `dance2_subject1` starting at local frame 180. Simulation state, actuator dynamics, residual action and observation history persist. The dance uses the height and tilt error thresholds in [the original replay](../sprite/replay.py).

## Wrist, waist and limb clearance

The waist yaw actuator has a 5 N·m limit. Wrist pitch and roll have 0.03 N·m limits. The revised controller reduces their effective proportional and damping gains by reconstructing position commands at each physics step. Wrist pitch and roll targets stay 3 degrees inside the respective joint limits before local feedback. The physical joint can still exceed the soft range under external load.

The left arm prepares for support before the hand contacts the floor. A posture adjustment opens the hips during a crossing step in the selected dance. At 50 Hz the controller uses measured distances between five geometry pairs to estimate clearance 50 ms ahead. When the predicted gap is small, it adjusts the hip or knee, or moves the right shoulder away from the hip. The previous right elbow clearance check and fast right knee and hip damping remain enabled. All distances come from the simulation model. There is no teleportation or clipping of actual joint states.

The fitting pass evaluated 384 parameter vectors in 12 rounds of 32 using four starts per vector. Sixteen candidates were compared on 40 starts apiece. Candidate 2 was selected for further evaluation. Candidate 13 reduced saturation further but had a hip–ankle contact in the comparison suite. The dance adjustment and distance feedback were developed after those trials.

## Paired comparison before the last dance refinement

The previous A and revised A used 500 matched trials with 400 distinct accepted placements. Seeds 41518 and 197347 used nominal conditions. Seeds 197347, 711204 and 863201 used `--stress`. Each group contains 100 cases. These data include tuning cases. All 500 runs for each controller finished the sequence without detected self-penetration or a joint exceeding its URDF speed. The median time to confirm standing was 6.62 seconds for both.

| Measurement | Previous A | Revised A |
|---|---:|---:|
| Median main joint saturation share during rise | 2.35% | 1.09% |
| Median longest continuous waist yaw saturation | 1,394 ms | 512 ms |
| Median total waist yaw saturation during rise | 3,415 ms | 1,587 ms |
| Median waist yaw RMS torque during rise | 3.83 N·m | 3.28 N·m |
| Median wrist pitch and roll saturation share during rise | 91.13% | 33.37% |
| Median time above 1° of wrist excess during rise | 156 ms | 49 ms |
| Largest wrist angle excess over the sequence | 6.79° | 2.45° |
| Largest angle excess across all joints | 6.79° | 2.74° |
| Median dance joint mean absolute error | 8.10° | 7.74° |

The main joint statistic counts joint samples reaching 99.9% of the original effort bound across 22 joints rated for at least 5 N·m. Wrist statistics use the four low-torque pitch and roll axes. Duration counts a time step once if any of those axes crosses the threshold. The speed ratio is absolute velocity divided by the URDF value for that joint. Contact checks count negative separation for enabled robot collision geometries. Peak wrist angle excess uses the measured joint position and the model's joint range.

## Final dance refinement

A first evaluation with seeds 2647000 through 2647029 completed all 3,000 sequences. The extended condition included five self-contacts during the dance. One of these also exceeded the left knee speed rating. There were no rise contacts or rise speed exceedances.

A further sweep tested 36 combinations on those incidents and previous difficult cases. The selected adjustment opens the hips by up to 1.6 degrees at two places in the dance and extrapolates the twelve leg targets by 8% of the last control increment, capped at 0.055 radians. It does not act during the rise, stand or handoff. Replaying all 3,000 original starts with matched disturbances gave 3,000 completed sequences without a self-contact or speed exceedance. The first 3,000 cases now serve as regression cases because they informed the adjustment.

## Placement studies with fixed controller parameters

```sh
for seed in 3835000 5103000 7164000
do
    python -m sprite.rise_study runs/lafan40/eval_001500/onnx "runs/rise/validation-$seed" --workers 8 --seed "$seed" --size 100 --batches 30
done
```

The study rotates through three conditions with disjoint placement seeds. Each group uses 1,000 accepted starts per study. The standard deviations in this table describe independent Gaussian observation noise.

| Condition | Floor friction | Target delay | Joint angle | Joint speed | Angular velocity | Fixed sensor rotation per axis |
|---|---|---|---|---|---|---|
| Nominal | 1.0 | 0 ms | 0 | 0 | 0 | 0 |
| Stress | 0.85–1.15 | 0–4 ms | 0.15° | 0.03 rad/s | 0.01 rad/s | 0 |
| Extended | 0.8–1.25 | 4–10 ms | 0.30° | 0.06 rad/s | 0.02 rad/s | ±0.5° |

The delay is constant within a trial in 2 ms increments. Inner feedback uses simulator state. Simulation does not cover IMU initialization, encoder offsets at boot, compliance of a physical chassis or real actuator dynamics. The scene compiler reports that the parent solver and integration settings take precedence over conflicting settings on the attached robot. All groups share the same model.

A completed trial may contain an angle excursion, self-contact or a speed violation. Check all metrics independently. Each output directory contains the configuration, sampled starts, per-batch JSON files, a summary and a flat CSV. The study replays failures, contacts and speed violations to save individual traces. The replays do not count toward the denominator. Repeat the command with the same directory to resume from finished batches. Use a new directory after changing the controller or study configuration.

The results support simulation evaluation only. Joint angle excursions remain an open issue, especially while the left hand supports body weight. The angle limits are compliant in MuJoCo. The tests do not establish hardware readiness.

## Observed results on the MacBook Pro

The same controller and update 1500 export ran in three studies of 3,000 distinct placements each. The first evaluated the dance revision. The second compared the fixed controller with an experimental controller. The third examined initial waist roll. The results below exclude the experimental controller, development trials, comparison trials and diagnostic replays. Before running the controller the sampler rejected 1,930 other placements, including 1,857 with a foot too close to the torso centerline, 72 with an arm too close, and one with initial self-contact.

| Condition | Completed | Completed without detected self-contact or overspeed | Trials with self-contact | Trials with overspeed |
|---|---:|---:|---:|---:|
| Nominal | 3,000 / 3,000 | 3,000 | 0 | 0 |
| Stress | 3,000 / 3,000 | 2,998 | 2 | 1 |
| Extended | 3,000 / 3,000 | 2,992 | 7 | 2 |
| Total | 9,000 / 9,000 | 8,990 | 9 | 3 |

Two trials had both self-contact and overspeed. Two of the ten affected trials had incidents during rise. The other eight had incidents during the dance. Standing confirmation took a median of 6.62 seconds. Median main joint saturation was 1.09% during rise and the median longest continuous waist yaw saturation interval was 510 ms. Peak torque reached 26 N·m.

Wrist pitch or roll exceeded the soft joint range by more than 1° in 8,992 trials and by more than 3° in seven. The median peak excursion was 1.50°, the 95th percentile was 1.89° and the maximum was 5.93°. Median time above 1° during rise was 58 ms. These figures explain why a completed trial still needs joint range checks.

Stress case 5103013, zero-based sample 57, had the largest speed violation. The left wrist and left foot had 12.19 mm of simulated overlap at 4.002 seconds. Right hip pitch reached 17.56 rad/s at 4.018 seconds against a rating of 9.30 rad/s. The robot recovered. A separate experimental change to the heel and hip response failed to stand in this trial and was discarded.

This trial started with 15.61° of waist roll. In the third study, 2,875 starts had at most 10° of absolute waist roll. Four of those trials had dance incidents. The remaining 125 starts had no incidents. No rise incident occurred in either group, so this study gives no evidence for using a 10° gate to prevent rise incidents. No such restriction was added.
