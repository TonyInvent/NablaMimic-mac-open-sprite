# OpenSprite Motion Controller v2.1.1 wrist gains

[English demo](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/download/opensprite-motion-v2.1.1/opensprite-motion-en.mp4) · [Offline Jetson guide](../../docs/jetson-253.md) · [Validation](validation.json) · [720 trials](trials.jsonl) · [Checksums](SHA256SUMS)

**All six wrists use Kp 8 N·m/rad, Kd 0.35 N·m·s/rad and a 3 N·m cap.** Both the controller profile and the compiled MuJoCo scene use those gains throughout rise, transfer, walking and dancing. The ONNX files for Recovery 09, XSoma walking and XMimic Pocket Funk are byte-identical to [v2.1](../controller-v2.1/validation.json). No retraining was performed. The supervisor, limits and joint order are unchanged. The [earlier three-policy experiment](../controller-v2/recovery/README.md) used different walk and dance weights.

The [lab report](../controller-v2/hardware/00PvNakb/README.md) describes wrist roll oscillation in the powered trial at 10/0.50. MuJoCo missed that oscillation. This change has **no powered validation**. The native wrist fault manager expects 10/0.50. Its compatibility with the new profile requires a separate lab review before powered testing. Keep protections enabled. This package is for offline replay and simulation only.

## Paired MuJoCo results

| Test | v2.1 (10/0.50) | v2.1.1 (8/0.35) |
|---|---:|---:|
| Full sequences with randomized physics | 120/120 | 120/120 |
| Stable balance after a velocity impulse | 116/120 | 114/120 |
| Original Xbox sequences completed | 720/720 | 720/720 |
| Original sequences passing contact and speed checks | 718/720 | 718/720 |
| Median wrist roll RMS speed, rad/s | 0.00390 | 0.00408 |
| 95th percentile, rad/s | 0.01269 | 0.01035 |
| Maximum, rad/s | 0.03256 | 0.03354 |

The speed rows summarize both roll joints over 7.0–9.0 seconds at 50 Hz in each of the 120 full randomized sequences without a push. The 95th percentile fell while the median and maximum rose slightly. RMS speed includes intended movement. It cannot establish whether a motor oscillates on the robot.

The six failed disturbance trials comprised four rise timeouts and two falls. Five disturbed trials exceeded wrist limits, reaching 13.27° of excess. In the separate 720-sequence suite, 301 starts were already outside wrist limits. None exceeded wrist limits after the first second. Two runs had self-contact of 0.238 and 0.752 mm. No speed threshold was exceeded. The largest joint excursion after entry was 2.25° at ankle pitch. A 378-second test completed two dances. The Mac offline replay matched all 3,500 targets exactly.

Simulated restarts from the recorded incident reached balance in 5/9 conditions at 5.0 seconds and 0/9 at both 5.2 and 5.4 seconds, unchanged from v2.1. These tests reuse one incident.

## Reproduce on the training Mac

Use the [Recovery 09 setup](../controller-v2/recovery/README.md#reproduce-locally) with the original checksum-verified v2.1 package at `runs/recovery/offline-rise`. The first command builds the profile from that package. The paired tests and report also need the earlier training outputs, test placements and v2 archive. Use fresh output paths.

```bash
source .venv/bin/activate
python scripts/recovery-wrists.py runs/recovery/offline-rise
export SPRITE_PYTHON="$PWD/.venv/bin/python"
(
  cd runs/recovery/offline-wrists
  bash opensprite-motion.sh --sim --record bundle/replay.npz
  bash opensprite-motion.sh --replay >../replay-wrists.log
  bash opensprite-motion.sh --endurance >../endurance-wrists.log
)
python scripts/recovery-bundle.py --wrist-patch --verify
python scripts/recovery-heldout.py --wrist-patch
python scripts/recovery-fit.py eval --split test --n 120 --tags opt09 --profiles all8 --output wrist-patch --stress all
python scripts/recovery-fit.py eval --split test --n 120 --tags opt09 --profiles all8 --output wrist-sequences --stress none --sequence
python scripts/recovery-report.py --wrist-patch
```
