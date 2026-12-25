# OpenSprite V2 rise training handoff | 00PvNakb

## MacBook Pro training update for the next candidate

**Use Kp = 8.0 Nm/rad and Kd = 0.35 Nm s/rad as the preferred training candidate for all six wrist joints** on both arms, covering Yaw, Pitch and Roll. Apply the candidate consistently to rise, walking and dance. Keep 10 / 0.50 as the original V2 baseline and 10 / 0.30 as a comparison. Preserve the recorded motor tables and deployed policies.

The later 12-second powered trial `i7VbumvB` confirmed upright at 7.20 s, entered transfer at 11.22 s and stopped at 16.22 s with `Unstable transition`. Both wrist Roll motors were oscillating before the transfer. During the last four seconds, measured Roll speed RMS was 5.70 rad/s left and 5.54 rad/s right. These observations belong to the later trial. The raw data below is from the original eight-second trial `00PvNakb`.

| Roll gains Kp / Kd | Stable simulated handoffs with V2 inertia | Limiter activations in the final 200 recorded samples, left / right |
| --- | --- | --- |
| 10 / 0.50 | 2 of 4 | 116 / 104 |
| 10 / 0.30 | 3 of 4 | 0 / 0 |
| 8 / 0.35 | 4 of 4 | 0 / 0 |

Only Roll changed in this sweep. The four MuJoCo cases used first send, last receipt, their midpoint and fixed 12 ms timing. The limiter counts come from a separate native encoder replay with fixed measured feedback and requested angles. The baseline simulation missed the observed vibration. With the last-receipt timing and lower assumed Roll armature values of 0.001 and 0.0005 kg m², 8 / 0.35 failed both handoffs. V2 assumes 0.005 kg m².

Compare the six-joint candidate with a Roll-only change under identical conditions. Report support during push-off, handoff success, wrist oscillation and tracking for each policy. Check the effective inertia and feedback timing before drawing hardware conclusions. The native wrist fault manager checks explicitly for 10 / 0.50, so flag that dependency for a separate runtime review. This request covers offline training and evaluation only.

## Training feedback

Use this run as a held-out failure case for Supine A, update 1000. First reproduce the recorded failure and the successful MuJoCo baseline. Then identify which training-side changes improve the transition from crouch to stable standing. Leave deployed policy outputs, supervisor thresholds, CAN encoding and runtime guards unchanged. Keep the original V2 weights as a baseline. Evaluate new candidates offline. Walking and dance were never reached.

Run `python3 verify.py` from this directory with NumPy installed. It checks hashes, time alignment, upright streaks, latency and the stored Jetson replay results. It does not execute ONNX or require robot hardware. See `comparison.png` and `release-manifest.json` for the alignment and checkpoint identity.

![Recorded and simulated rise trajectories](comparison.png)

## What stopped the robot

- The actor raised `RuntimeError: Rise timeout` at policy tick 400, sample 402, 8.00 s. The parent then tried to unpack a 265-byte result from a closed pipe. CAN reported `policy IPC client disconnected`. The user-supplied console trace and independent playback agree. No drive fault, no hip feedback saturation, zero native deadline misses. All 31 drives reported disabled at shutdown.
- Input replay exactly reproduced all 400 returned target vectors (12,400 joint values) before the same exception. These are the supervisor's requested joint angles, before final motor encoding. No result exists at tick 400.
- The rise supervisor requires a 50-sample upright streak by tick 400 at 50 Hz. The first qualifying sample must therefore occur by tick 351. The only upright span was ticks 363 through 395 inclusive, 7.26 to 7.90 s, 33 samples. The stationary flag was never true. At tick 396 the IMU-derived root vertical alignment Rzz fell to 0.8925, below the 0.90 gate. Estimated root height was 0.4244 m and inferred contact was feet-only. By tick 400 Rzz was 0.8331. Extending the time window alone would still have lost this streak.
- Height and inferred contacts come from joint encoders, IMU and the lowest modeled geometry. They do not measure floor reaction, slip or restraint tension. An upright flag does not prove independent standing.

## Where to focus

1. **Inspect ticks 240-290, especially 250-280.** The robot's estimated root height fell from 0.329 m at tick 250 to 0.225 m at 270. At 270 the six MuJoCo runs were at 0.445-0.467 m. The robot's left knee was at 1.772 rad versus 0.912-1.026 rad. The controller requested 1.51 rad on the recorded state at tick 270. At 280 the recorded knee was 1.820 rad and the request was 1.59 rad. Track both actions and actual motion to distinguish a change in policy response from tracking error. Do not use the failing actions as imitation labels.
2. **Check earlier differences before attributing cause.** Inspect waist yaw around ticks 75-100, and right wrist Roll and contact geometry at ticks 175-220. At tick 195 the right wrist Roll measured about -0.79 rad while the powered-pose first-send model was near -0.08 rad. Wrist contact, friction, arm placement, ankle linkage response, compliance, battery mass distribution and any restraint loading are hypotheses. Validate against synchronized video or additional trials before fitting a specific mechanism. The IMU log reports 13 clipped accelerometer samples, first near 1.45 s, longest episode 3.75 ms. No IMU fault triggered. Check orientation drift independently.
3. **Model the actual actuator path.** Keep the same V2 profile and observation history. Compare nominal simulated actuation against the existing position envelope, quantized PD, 50 Hz target hold, 500 Hz ankle computation, wrist contact time constant of 10 ms in the Jetson simulation, and measured lag. Right wrist pitch and roll recorded 3 and 5 limited commands respectively, both recovered. Right wrist roll reached -3.452 Nm in CAN telemetry. The hip CAN mapping is +/-28 Nm, the peak specification is 40 Nm, and the V2 command cap is 36 Nm. They represent different quantities. The TSV commissioning values precede live overrides. Read the effective cap from `active/can.json`.
4. **Evaluate recovery in closed loop.** Vary floor friction and timing independently. Test the rise from the measured initial state. Use perturbed short rollouts near ticks 230-270 to investigate support transfer. Preserve or reconstruct policy history and phase for any intermediate reset. Root translation, foot slip and contact forces are unobserved, so test multiple plausible initial velocities and contact conditions. If the failure can be reproduced, compare V2 against candidates trained for earlier sustained foot support, knee extension and low residual tilt rate through the hold. Avoid rewarding a transient torso rotation. Confirm stable transfer through zero-velocity balance.
5. **Report held-out metrics.** Include first upright tick, longest uninterrupted upright streak by tick 400, first lost-upright reason, stationary duration, transfer and balance completion rates, and per-window joint errors. Compare distributions across seeds with matched initial states. Include a timing-only ablation and contact/actuation ablations. Keep this single trial separate from independent validation. A timeout is a symptom. No unique physical cause was identified.

## Timing evidence and limits

All five fresh preflight simulations passed. Six additional comparisons cover two timing schedules each for the preflight, the powered trial timing, and the powered trial timing plus initial pose. All six reached a stable handoff. Their first upright ticks ranged from 278 to 283. Timing and starting pose alone did not reproduce the delay in this model.

The powered trial's oldest-feedback to last-driver upper bound was 11.585 ms median, 12.156 ms P99 and 14.470 ms maximum. Last observed TX timestamp receipt was 12.879 ms P99 and 15.451 ms maximum. These are timing proxies. They do not measure actuator response. Use the 400 recorded groups in sequence to preserve correlations and bus skew. For these comparisons only, after tick 399 the independent disabled XSoma trace filled the remainder of the 800-tick schedule. There is no powered data beyond tick 400.

## Data map

- `active/supervisor.csv` has initialization at sample 1. Policy tick i uses sample i+2. The first 400 policy samples have returned targets. Sample 402 has blank request fields. Feedback precedes the same row's new command. Motor angles and velocities are in motor coordinates. Requested angles are joint coordinates. Use the supplied kinematics and explicit column names.
- `replays/robot.csv` contains joint coordinates, inferred height, Rzz and modeled support flags from the exact 69-element sensor input. Each paired simulation CSV uses the same geometric reconstruction for comparison. The actual MuJoCo scene flags and handoffs are summarized in `replays/models.json`. Use the native controller's flags for supervision. `replays/playback.json` holds the recorded-state replay check.
- `replays/timing.npz` contains 400 x 31 integer nanosecond offsets from each group's oldest feedback. Columns follow `motor_names`. Use row minimum of `first_call_ns`, row maximum of `driver_upper_ns` or row maximum of `tx_receipt_ns` as separate timing models. They are alternative offsets from a shared origin. Never add these offsets together. The export includes only coherent group sends. The raw TX trace includes additional refresh frames.
- `active/` contains the original CAN and session reports, TX and timing CSVs and motor tables. `sim/` contains the preflight pose and original simulation results. The boot identifier was removed from `sim/report.json`. The standalone Mac check uses only `verify.py` and the bundled evidence.

## Reproduction notes

Baseline code revision [b9adff8](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/tree/b9adff85878d861f624317b51f948861024e8119) identifies the V2 training release. The Jetson used a separate native transport. This dataset contains measurements and offline results. No live control software or weights are included.

Each pair of replay files uses either the first group send or the last recorded TX receipt to approximate application time. `preflight_*` uses the disabled preflight pose and timing. `powered_timing_*` substitutes the 400 measured powered groups. `powered_pose_*` also substitutes the first measured policy pose. The two preflight replays reproduced the corresponding original preflight results. Root height is inferred by aligning the lowest modeled geometry with a flat floor. Rzz is the vertical component of the root's up axis. Upright requires modeled floor contact through feet only, root height above 0.38 m and Rzz above 0.90.
