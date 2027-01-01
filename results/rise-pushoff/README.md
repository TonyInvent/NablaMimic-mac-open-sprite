# Reducing backward motion as the hands leave the floor

[Side-by-side MuJoCo video](push-off.mp4) · [Results](validation.json) · [Pitch target corrections](angles-deg.json)

**Offline candidate.** The change reduces backward falls under the tested disturbances. It does not establish hardware recovery. Keep the current Jetson controller and protections in place. The earlier recorded trial and synthetic rollouts do not include the latest powered runs.

## What the measurements show

[Trial 00PvNakb](../controller-v2/hardware/00PvNakb/README.md) contains joint and orientation measurements. We rebuilt the pose and estimated the whole-body center of mass with MuJoCo. Forward is horizontal and perpendicular to the projected pelvis left axis. Zero is the midpoint of the two foot collision boxes, even when only one is loaded. This relative measure cancels unknown horizontal root translation. It does not measure center of pressure or the actual support polygon.

| Time | Pelvis relative to feet | Estimated center of mass relative to feet |
|---|---:|---:|
| 4.8 s | −14.2 cm | +5.1 cm |
| 5.0 s | −20.1 cm | −1.8 cm |
| 5.2 s | −28.1 cm | −14.4 cm |
| 5.4 s | −30.0 cm | −25.9 cm |

Some hip retreat is normal when the robot raises its torso. In this [reconstruction](geometry.csv), the center of mass also moved behind the feet as the pelvis dropped. No calibrated force data establishes which contact caused that motion. In the nominal simulation, hand support dropped below 1 N around 4.72 s. Between 4.60 and 5.00 s the signed foot impulse changed from −1.61 to −1.08 N·s, while the upward foot impulse changed from 65.08 to 65.77 N·s. These are integrated simulated contact forces projected onto the instantaneous forward and vertical axes.

## Change and selection

The baseline is the [Jetson Landing Phase stack](../../runtime/README.md) at commit 484c0d7. The candidate adds three smooth pulses to the existing 401 × 31 rise offset table. Only ticks 211–281 (4.22–5.62 s) change. The columns in the angle file are left hip, knee and ankle pitch followed by the right equivalents. Rows peak at 4.56, 4.92 and 5.28 s. The largest target change is 3.91°. These are position offsets before the existing command envelope.

The search used 12 generations of 22 profiles with 14 paired training placements per generation. Scoring favored early weight transfer, height and upright support while penalizing falls, excessive speeds and wrist excursions. We selected the second generation mean and reduced its amplitude to 78% after a scale sweep on development poses, recorded timing and the nominal sequence. The full correction reduced post-transfer stability in the timing sweep. Timing and standard tests were used during development. We froze the final profile before generating fresh placements with seed 61591 and disturbances with seed 9201.

Recovery 09, XSoma Landing Phase and XMimic Pocket Funk ONNX files are unchanged. So are all gains, torque caps, joint bounds, the supervisor and the scene. All six wrists retain 8/0.35 and 3 N·m. No live runtime checks or release pins were modified.

## Final paired tests

| Test | Original | Adjusted |
|---|---:|---:|
| [Backward disturbance](balance-fresh.jsonl) — reached walking mode | 94/120 | 110/120 |
| Stable two seconds after handoff | 83/120 | 96/120 |
| Pelvis over 20 cm behind feet during 5.0–5.6 s | 26/120 | 9/120 |
| Center of mass over 5 cm behind feet in that window | 29/120 | 10/120 |
| [Fresh unperturbed sequences](sequence-fresh.jsonl) — reached walking mode | 120/120 | 120/120 |
| Full sequences ending stationary after dance and return | 57/120 | 50/120 |
| [Recorded timing](timing.jsonl) — reached walking mode | 120/120 | 120/120 |
| Recorded timing — stable two seconds later | 115/120 | 112/120 |
| [Standard](base-standard.jsonl) [Xbox](candidate-standard.jsonl) sequences completed | 81/120 | 81/120 |

The disturbed trials add a synthetic backward root speed of 0.22–0.55 m/s and a local backward pitch rate of 0–0.8 rad/s at a sampled tick from 229 to 252. The video shows selected trial 56 with the disturbance at 4.58 s. Playback slows to quarter speed and the left panel freezes at timeout. Each comparison uses the same starting pose, physics and random inputs. The impulse is a sensitivity test, not an estimate of hardware force. The two-second check requires 20 consecutive stationary upright samples at the end. In the adjusted group 10 rises timed out and 14 more had not settled. Wrist excursions remained in 10 disturbed trials and speed excursions in 19, sampled at 50 Hz during the push-off window.

The fresh tests use 10–14 ms nominal delay with jitter, randomized inertia, friction, compliance, pelvis mass and center of mass, and a uniform 0.05 rad position margin. The timing test instead uses historical first-send or last-receipt timing, lab joint bounds and 12 ms after the recorded interval. Mean signed foot impulse changed from −0.89 to +0.12 N·s under these conditions. The simulation uses serial joint dynamics. A separate nominal offline check mapped feedback through the FreeCAD ankle solver at 500 Hz. The minimum simulated ankle motor hard-limit margin over the correction window was 0.53 rad. This check excludes actual drive dynamics.

**Remaining issues.** On the fresh unperturbed sequences, 65 adjusted runs never entered dance, including runs that lost balance during walking. Seven adjusted runs lost balance after handoff versus five originally. The standard suite also had one adjusted invalid simulation during walking at tick 857. With [historical restarts](restarts.jsonl) from the measured pose at 5.0 s, both policies reached stable balance in 5/9 cases. Neither recovered from 5.2 or 5.4 s. Those conditions reuse one incident. The next experiment should gate the correction on measured backward motion and verify the stationary transition using synchronized new Jetson logs.

## Reproduce offline on the training Mac

Use a fresh `runs/push` directory, the verified v2.1.1 archive extracted at `runs/recovery/offline-wrists`, the local XSoma repository and the existing training environment. The installer for the candidate deliberately leaves the lab runtime separate.

```bash
source .venv/bin/activate
python runtime/stage_walk.py landing-phase runs/recovery/offline-wrists ../xsoma-open-sprite/results/opensprite/landing-phase/actor runs/push/base
python scripts/stage-pushoff.py
python scripts/rise-pushoff.py balance --fresh
python scripts/rise-pushoff.py sequence --fresh
python scripts/pushoff-timing.py
python scripts/video-pushoff.py
```

The [historical check](../../scripts/check-pushoff.py) also needs the extracted v2 release at `runs/v2/unpacked`. The [force diagnostic](../../scripts/pushoff-forces.py) uses the device-free geometry build of `runtime/build/xsoma_check.so`. The optional fit and dev modes use the earlier [recovery data](../controller-v2/recovery/README.md) and do not replace the selected angle file. The offline archive is at `runs/push/pushoff-offline.tar.gz`. Verify its internal SHA256SUMS and run `bash opensprite-motion.sh --replay` from an extracted copy.
