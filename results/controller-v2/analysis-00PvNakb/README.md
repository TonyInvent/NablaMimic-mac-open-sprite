# OpenSprite v2 • Why the rise missed the handoff

**The recovery problem starts by 5.0–5.2 s.** The pelvis rotates toward upright while inferred height falls and the left knee flexes again. The recorded history drives alternating requests that repeatedly hit the existing position envelope. The motor cannot be diagnosed from the requested angles alone. No single physical cause is established.

[Original handoff and limitations](../hardware/00PvNakb/README.md) · [Gate outcomes](gates.csv) · [Aligned samples](aligned.csv) · [Window errors](windows.csv) · [196 additional simulations](experiments.csv)

![Hardware and replay ranges, knee target before and after the envelope](rise.png)

## What stopped the robot

At checkout `3b25d17` the supplied verifier passed all 27 file checksums and alignment assertions. The recorded Jetson playback matched 400 target vectors exactly and raised **Rise timeout** at tick 400. Sample 402 has no returned target. The pipe and CAN disconnect were downstream of the timeout. The trace records no drive fault or native deadline miss. There were no hardware walking or dance samples.

The supervisor needs 50 consecutive upright observations by tick 400. The robot first qualified at 363, already 12 ticks later than the last possible start. Tick 396 broke the streak when Rzz fell to 0.8925, with inferred feet-only support and height 0.4244 m. The stationary flag never asserted. Adding time would not have preserved this streak.

| Trace | First upright | Longest streak through 400 | Stationary samples through 400 | Transfer | Velocity |
|---|---:|---:|---:|---:|---:|
| Hardware | 363 | 33 | 0 | — | — |
| Preflight, first send | 283 | 118 | 81 | 482 | 632 |
| Powered timing, first send | 283 | 118 | 81 | 482 | 632 |
| Powered pose and timing, first send | 283 | 118 | 81 | 482 | 632 |
| Preflight, last receipt | 280 | 121 | 69 | 479 | 629 |
| Powered timing, last receipt | 282 | 119 | 85 | 481 | 631 |
| Powered pose and timing, last receipt | 278 | 123 | 61 | 477 | 627 |

All six stored simulations reached stable balance. Their first upright ticks agree with the geometric CSV flags. Streaks and stationary counts are computed from those flags over the common 401 samples. At 50 Hz, 61–85 stationary samples represent 1.22–1.70 s total. Native events and outcomes come from `models.json`. The six comparisons share a simulator and are not six independent hardware trials.

## Separate the request from the response

The compact update-1000 ONNX model was run locally on the measured history. Motor offsets, signs and differential transforms reproduce all recorded joint angles. The inferred IMU mount maps XYZ to −Z, −Y, −X and reproduces Rzz. The local controller timed out at tick 400. This reconstruction matched **12,397 of 12,400** logged requests within 0.000005 rad after applying `Controller.inner` and the recorded joint bounds. The exceptions are waist roll at ticks 258, 291 and 292, with a maximum discrepancy of 0.146 rad. Resolve these against the native implementation before claiming exact parity. The bundled Jetson parity check is separate.

| Time | Hardware height (m) | Six replays (m) | Left knee before envelope | Logged request | Measured knee | Simulated knee |
|---|---:|---:|---:|---:|---:|---:|
| 5.00 | 0.329 | 0.341–0.351 | 1.439 | 1.439 | 1.455 | 1.636–1.669 |
| 5.20 | 0.277 | 0.402–0.410 | 2.492 | 1.592 | 1.452 | 1.231–1.357 |
| 5.40 | 0.225 | 0.445–0.467 | 0.950 | 1.508 | 1.772 | 0.912–1.026 |
| 5.60 | 0.273 | 0.453–0.485 | 0.070 | 1.586 | 1.820 | 0.564–0.875 |

Angles are radians. The pre-envelope column is the supervisor target after policy decoding and rise corrections. Feedback precedes the same tick's command. No simulation targets are available in the six CSVs. The new local runs supply separate action comparisons.

* At tick 250 the real left knee was already **more extended** than every simulated knee. By tick 262 the decoded target was 2.844 rad, asking for strong flexion. By tick 280 it had swung to 0.070 rad. The policy response changed direction repeatedly.
* For this knee the position envelope is centered at q + 5 dq / 130 with half-width 26 / 130 rad. The inferred instantaneous PD request reached the equivalent of +26 N·m on 12 ticks and −26 on 14 of 31 ticks. In the fresh last-receipt, unit-friction held-target baseline the envelope changed this knee on 3 of 31 ticks. These counts do not measure delivered torque or CAN saturation.
* The left knee's median hardware-to-replay RMSE increased from 0.090 rad over ticks 230–249 to 0.677 over 250–280. Its RMS difference from the **previous** logged request was 0.193 rad in the latter window. This lagged comparison is a diagnostic, not a tracking error decomposition. Right shoulder roll and right hip pitch also diverged by 0.473 and 0.472 rad. The event involves the whole body.
* At tick 260 Rzz was already 0.924 but angular speed was 5.66 rad/s. At 270 Rzz was 0.967 with the pelvis still low. By 280 the modeled right sole was 0.128 m above the lowest geometry while the left was at floor level. Contact load, absolute translation, slip, and restraint tension were not measured. Geometry cannot establish weight distribution.
* Earlier deviations matter. Waist yaw RMSE was 0.369 rad over ticks 75–100. Right wrist roll reached −0.793 rad at tick 195 versus −0.085 to −0.034 in simulation. The latter gap narrowed substantially by tick 245. The 13 clipped accelerometer samples warrant an independent attitude check. Agreement with logged Rzz validates the coordinate conversion only.

## Closed-loop probes

All 196 new runs used the unchanged v2 policy and supervisor in a local MuJoCo plant. These are sensitivity tests, separate from the Jetson simulations. Success here requires reaching velocity mode, then retaining or regaining 20 stationary upright ticks by the end of another 100 zero-command ticks. No Xbox commands were issued.

**Restarts.** Restore phase, ten-frame history, previous raw actions and controller state by replaying every preceding observation. Initialize the plant with measured angles, angular rates, IMU orientation, inferred root height and the preceding logged target. Absolute XY is arbitrary on the plane. Cross floor friction 0.85, 1.00 and 1.15 with three root velocities, zero, half and full cancellation of the lowest foot point's velocity. This brackets uncertainty and assumes neither known slip nor measured foot fixation. At tick 230 even the lower foot is above the inferred floor. Hidden contact impulses, restraint and actuator state cannot be recovered.

| Restart | Upright confirmed | Entered transfer | Balanced |
|---|---:|---:|---:|
| 230 / 4.6 s | 6/9 | 6/9 | 6/9 |
| 240 / 4.8 s | 7/9 | 7/9 | 7/9 |
| 250 / 5.0 s | 4/9 | 4/9 | 3/9 |
| 260 / 5.2 s | 0/9 | 0/9 | 0/9 |
| 270 / 5.4 s | 0/9 | 0/9 | 0/9 |

All 18 late restarts timed out. From tick 260, simulated height at tick 270 ranged from 0.173 to 0.244 m, covering the observed 0.225 m. This reproduces the low crouch from the measured state. It does not establish what put the robot into that state. The tested grid is not a probability distribution.

**Matched full starts.** All 18 combinations of position envelope refreshed at 500 Hz or held at 50 Hz, three friction values and instant/first-send/last-receipt timing reached balance. The measured schedules use the first 400 groups in order, rounded to the 2 ms plant step. Delayed cases use fixed 12 ms thereafter. First-send and receipt offsets are alternatives. The oldest-feedback to driver-upper median was 11.585 ms and P99 12.156 ms. These proxies cannot measure physical motor latency. Another 36 runs added a first-order 2, 4 or 8 ms torque lag except at the ankles. 35 balanced. The single timeout still reached 0.464 m at tick 270, unlike hardware.

**Waist yaw.** The released scene clamps this axis at ±5 N·m. The active CAN report lists a 36 N·m command cap and up to 14.64 N·m feedback magnitude. They refer to different points in the actuator path. Changing only the simulated plant clamp from 5 to 10 N·m reduced median yaw RMSE from 0.350 to 0.073 rad over ticks 75–100 across nine held-target pairs. All 27 extra trials at 10, 15 and 36 N·m still balanced. This identifies an early modeling sensitivity. It does not justify changing a physical limit.

**Wrist screen.** Below, only simulated actuator gains changed. The software envelope retained the released profile. Wrist geom solref was set to 10 ms before MuJoCo contact mixing. The first column crosses two timing proxies and three roll armatures (0.005, 0.001, 0.0005 kg m²) at the measured start. The next uses the same eight packaged poses per condition, nominal armature and last receipt. Roll speed is the median across those eight of bilateral RMS over ticks 250–280. Both-feet-only contact had the same median, 3.5 of 31 ticks, across all five groups. Contact count does not measure impulse.

| Plant gains Kp / Kd | Timing × inertia | Eight poses | Roll speed (rad/s) |
|---|---:|---:|---:|
| 10 / 0.50 baseline | 3/6 | 6/8 | 0.683 |
| 10 / 0.30 roll only | 4/6 | 6/8 | 0.895 |
| 10 / 0.30 all six | 6/6 | 8/8 | 0.878 |
| 8 / 0.35 roll only | 4/6 | 7/8 | 0.747 |
| 8 / 0.35 all six | 6/6 | 8/8 | 0.713 |

This simplified plant omits the exact native encoder, packet skew, quantized PD, linkage dynamics and fault manager. It does not reproduce the lab's reported lower-inertia failures reliably. Do not extrapolate from these small counts. The later vibration in `i7VbumvB` is separate evidence. Only `00PvNakb` was replayed here.

## Training proposal

1. **Make the training actuator path match the supervised target.** Keep the v2 checkpoint and an unchanged evaluation environment. Add the deployed gain shaping, position envelope and bounds before the simulated motor, with 50 Hz hold and measured group delays. Validate the native encoder offline including quantization, nonlinear ankle response at 500 Hz, wrist limiter and per-bus timing. Separate feedback range, command cap and plant effort. For hips ±28 N·m is the telemetry mapping, 36 the live command cap and 40 the peak specification. Calibrate waist yaw and wrist armature on separate data. Compare encoder, lag and contact changes independently.
2. **Train recovery before the collapse.** Fine-tune from update 1,000 with an initial mix of 50% ordinary tracking, 30% simulated Supine A perturbations around ticks 220–250 and 20% later recovery and hold. Generate synthetic state histories by running the current policy into each disturbance. Randomize palm and sole friction separately, compliance, ankle lag, body mass distribution and initial velocity. Preserve phase and previous raw action. Keep this hardware trace out of training and checkpoint selection. Do not imitate its failing commands.
3. **Reward support through extension.** Use simulation-only contact loads, foot velocity and center-of-mass motion for reward or critic inputs. Reward sustained support as the hands unload, height gain with controlled knee extension, low residual tilt rate and stable standing through the zero-speed XSoma handoff. Penalize repeated opposite-limit demands and sustained pre/post-envelope separation while retaining enough push-off impulse. Compare with the unchanged reward. Keep the original 50-tick test and timeout.
4. **Compare gains consistently offline.** Prioritize 8 / 0.35 on all six wrists alongside roll-only, 10 / 0.30 and original 10 / 0.50. Retrain rise, walking and dance under each selected profile, separately from these fixed-weight plant probes. Use matched seeds and unseen placements, report hand impulse, time to stable feet, wrist RMS and excursions, deadline margin, gait velocity error, dance tracking and return to balance. The native wrist manager explicitly checks 10 / 0.50. Candidate gains require separate runtime review.
5. **Freeze the interface.** Preserve 31 joint order and units, 50 Hz timing, rise history [1,10,99], waist [1,3,3], frame [1], two [1,31] outputs, XSoma [batch,993] with batch 1 at runtime, XMimic [1,10,105] plus frame, model switching and reset semantics. Keep CAN, guards, supervisor gates, timeouts and deployment files unchanged. Regress on fresh seeds and the 720 placement suite, then report this held-out diagnostic separately. No retraining or hardware changes were performed.

## Reproduce

From the repository root, use a trusted extracted [v2 release](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/tag/opensprite-motion-v2) at `runs/v2/unpacked`. Check the archive against [SHA256SUMS](../SHA256SUMS) first. The diagnostic imports the extracted runtime. Use Python with NumPy, SciPy, ONNX Runtime CPU and MuJoCo 3.17.0. Matplotlib is only needed for the plot.

```bash
(cd results/controller-v2/hardware/00PvNakb && python3 verify.py)
python3 scripts/analyze-rise-00PvNakb.py runs/v2/unpacked --sweep
python3 scripts/plot-rise-00PvNakb.py
```

The [analysis script](../../../scripts/analyze-rise-00PvNakb.py) uses inclusive tick ranges. In `experiments.csv`, pose −1 denotes hardware initialization, roll8/all8 select 8 / 0.35 and roll10/all10 select 10 / 0.30. In `windows.csv`, each simulation column is RMSE against hardware and the median is over six RMSEs. Height is in meters, Rzz is dimensionless and joint angles are radians. The [plot script](../../../scripts/plot-rise-00PvNakb.py) reads only the aligned CSV.
