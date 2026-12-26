# OpenSprite recovery candidate 09

> [v2.1.1](../../controller-v2.1.1/README.md) supersedes the original wrist profile. It uses 8/0.35 with the same three v2.1 policies. The tables below describe the earlier experiments.

**[OpenSprite Motion Controller v2.1](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/tag/opensprite-motion-v2.1) ships the rise-only candidate.** Only the rise decoder output weights changed. The package keeps both v2 companion policies and all six wrist gains at 10 / 0.50. The three-model experiment with 8 / 0.35 is included here for comparison only. Both configurations still fail late restarts of the held-out incident. This release is for offline use only.

[Compare v2 with v2.1 in MuJoCo](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/download/opensprite-motion-v2.1/recovery-comparison-en.mp4) · [v2.1 replay on Jetson 253](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/blob/opensprite-motion-v2.1/docs/jetson-253.md) · [Summary and model hashes](summary.json) · [Hardware investigation](../analysis-00PvNakb/README.md) · [Original incident](../hardware/00PvNakb/README.md)

## Method

The starting decoder is the released Supine A ONNX model from update 1,000. We checked every decoder layer against the saved EMA checkpoint. Only its 256 × 31 output matrix changed. The encoder, hidden layers, embedded reference, raw-action feedback, 31 joint order, ONNX signatures, 50 Hz controller and original v2 phase corrections stayed fixed. This is a targeted MuJoCo fine-tune, with no new claim about the 40-motion bank. The actor checkpoint is for Supine A research.

* Train, development and test use separate placement seeds 42051, 42052 and 42053. We collected 144 synthetic rollouts. Half received an instantaneous root velocity and angular velocity change between ticks 220 and 265. No hardware samples or failing actions entered the fit, score or checkpoint selection.
* The first stage fits regularized corrections from decoder activations. It uses the feasible position targets and the phase median of 32 successful, low-rate rollouts. Outside the push-off window the regression anchors the original outputs.
* The second stage searches a 30-dimensional set of decoder updates using ten generations, 15 candidates and 14 paired training starts per generation. It scores confirmed upright, handoff into zero-command balance, height, angular speed, knee extension, clipping, foot contact, wrist limits and speed excursions. The same software envelope is active during training. There is no added runtime network.
* The experimental six-wrist profile uses 8 / 0.35 and 3 N·m. XSoma Arm Swing and XMimic Pocket Funk Floor were each retrained for 1,000 iterations under that profile. Their reported training wall times were 140.2 and 164.6 seconds. The dance export completed 960 frames with 2.54° joint RMSE. The walking export's maximum numerical error was 1.79e-6.
* Candidate 09 reached balance in 63 of 64 disturbed development starts, compared with 48 for the original rise network under the candidate profile. We froze this checkpoint before test and hardware evaluation. We then evaluated the same rise checkpoint with the original wrist profile and companion policies as a separate exploratory comparison.

## Fresh synthetic trials

Each column uses the same 120 new poses. Disturbed starts include a synthetic velocity impulse. The sequence trials use the same randomized plant without the impulse. The software holds bounded setpoints at 50 Hz with 500 Hz MuJoCo physics, synthetic 10–14 ms base lag with jitter, floor and wrist friction variation, contact compliance, pelvis mass and center-of-mass variation, wrist roll inertia and waist yaw plant saturation variation. These are offline approximations. The exact native quantized CAN encoder, fault manager, restraint and ankle linkage dynamics are absent. The synthetic bound uses a uniform 0.05 rad margin.

| Configuration | Disturbed balance | Mean left knee limited ticks of 31 | Mean feet-only bilateral ticks of 31 | Unperturbed full sequences |
|---|---:|---:|---:|---:|
| Released v2 | 98/120 | 7.11 | 8.45 | 113/120 |
| New rise only, original gains | 116/120 | 2.35 | 14.76 | 120/120 |
| New rise, walk and dance, 8 / 0.35 | 114/120 | 2.05 | 15.19 | 119/120 |

Balance requires entering velocity mode, then satisfying the stationary upright streak at the end of another 100 ticks. Full sequences require the dance and return to walking. The all-new set fell in the first walk at tick 874 on test index 61. Completion alone does not enforce physical limits. In disturbed tests, speed excursions sampled at 50 Hz occurred in 36, 14 and 12 trials respectively. Wrist excursions after entry occurred in 21, 5 and 5. Peak wrist excess still reached about 13° in severe disturbed states. The nominal 720-case checks below use the original 500 Hz instrumentation.

With the new companion policies and fixed rise, a separate gain sensitivity screen yielded 116/120 at 10 / 0.50, 115/120 with only roll at 8 / 0.35, 117/120 with all six at 10 / 0.30 and 114/120 at 8 / 0.35. This small spread does not establish a winning hardware profile. These are gain substitutions in simulation, not retrained models for every combination.

The comparison video illustrates test index 38. It shows a v2 timeout and recovery by v2.1, using the same sampled disturbance at 4.76 seconds. It is a selected synthetic example. The left image freezes at timeout and the critical interval runs at half speed.

## Held-out hardware diagnostic

The 45 history-preserving resets reuse the measured state, previous logged setpoint, last-receipt schedule, three friction values and three root translation estimates from the original study. Each actor rebuilds its own raw-action history. Success counts are sensitivity results within a single trial.

| Restart | Original v2 | Rise only | All three new |
|---|---:|---:|---:|
| 4.6 s | 6/9 | 6/9 | 6/9 |
| 4.8 s | 7/9 | 9/9 | 9/9 |
| 5.0 s | 3/9 | 5/9 | 5/9 |
| 5.2 s | 0/9 | 0/9 | 0/9 |
| 5.4 s | 0/9 | 0/9 | 0/9 |

On the fixed hardware observation stream the new head activated the knee position envelope on 28 of 31 ticks from 250 through 280, compared with 26 for v2. Fixed observations also force the same timeout. The improvement is in earlier simulated prevention. Recovery after the measured collapse remains unproven. A next experiment should generate deeper low-height, high-angular-rate states entirely in simulation and score recovery over held-in synthetic restarts, with independent trials reserved for confirmation.

## Original sequence regression

Both variants finished 720/720 original virtual Xbox sequences and passed 718/720 with the original self-contact and speed criteria. V2 had passed 720/720. Neither variant exceeded the speed threshold in this suite. Each had two self-contact cases, up to 0.311 mm for rise only and 0.752 mm for the three-model variant. The latter involved the right upper arm and hip around 4.79 seconds. Wrist limits held after the first second, with 301 placements already slightly outside wrist limits on entry. The largest ankle excursion was 2.21° for rise only and 2.64° for all three. Both variants completed the 378-second two-dance test and replayed 3,500 control targets with zero error.

## Reproduce locally

Use the prepared training environments described in [v2](../../../docs/opensprite-motion-v2.md). The scripts expect a trusted extracted v2 archive at `runs/v2/unpacked`, the v2 EMA update 1000 in `runs/v2/lafan40/ckpt`, the original six placement batches in `runs/v2/v2-selected`, and sibling XSoma and XMimic training environments. Run from the repository root with a fresh `runs/recovery` directory. These entry points never talk to the robot.

```bash
source .venv/bin/activate
python -m sprite.recovery_profile starts
bash scripts/train-recovery-companions.sh walk
bash scripts/train-recovery-companions.sh dance
python scripts/recovery-fit.py collect
python scripts/recovery-fit.py fit
python scripts/recovery-fit.py eval --split dev --n 64 --output dev --tags base leg3 leg30 body3 body30 knee3 knee30 clip3 clip30 --stress all
python scripts/recovery-fit.py search --workers 8
python scripts/recovery-fit.py eval --split dev --n 64 --output opt-dev --stress all --tags base clip3 opt{00..09} --companions
```

The next commands reproduce the evaluation for the selected run. The checkpoint was fixed at opt09 before opening the hardware trace. A rerun may differ numerically on another platform.

```bash
function evaluate_recovery_test() {
  python scripts/recovery-fit.py eval --split test --n 120 "$@"
}
evaluate_recovery_test --tags base --profiles v2 --output original-test --stress all
evaluate_recovery_test --tags opt09 --profiles v2 --output rise-only --stress all
evaluate_recovery_test --tags base opt09 --profiles all8 --output matched-test --stress all --companions
evaluate_recovery_test --tags opt09 --profiles v2 roll light --output gains-test --stress all --companions
evaluate_recovery_test --tags opt09 --profiles all8 --output clean-test --stress none --companions --sequence
evaluate_recovery_test --tags base opt09 --profiles v2 --output v2-sequences --stress none --sequence
export SPRITE_PYTHON="$PWD/.venv/bin/python"
function check_recovery_bundle() {
  local suffix="$1"
  shift
  python scripts/recovery-bundle.py --tag opt09 --verify "$@"
  python scripts/recovery-heldout.py "$@"
  (
    cd "runs/recovery/offline$suffix"
    bash opensprite-motion.sh --sim --record bundle/replay.npz
    bash opensprite-motion.sh --replay >"../replay$suffix.log"
    bash opensprite-motion.sh --endurance >"../endurance$suffix.log"
  )
}
check_recovery_bundle ""
check_recovery_bundle "-rise" --rise-only
python scripts/recovery-report.py
python scripts/recovery-video.py
```

The offline archives contain independent model hashes and recorded replays. The native wrist fault manager explicitly expects v2 gains. Its logic, original model pins, supervisor timeouts, CAN encoding, position guards and native deployment scripts were left alone. The v2.1 release uses the archive built with `--rise-only`. No hardware installation was performed.
