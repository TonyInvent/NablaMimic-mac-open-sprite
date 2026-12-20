# OpenSprite v5 on Apple silicon

[Download the 40-motion video](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/download/opensprite-lafan40-v1/opensprite-lafan40.mp4) · [Checkpoint comparison](../results/lafan40/comparison.csv) · [Resolved run configuration](../results/lafan40/config.resolved.toml)

For a simulated floor start with the same export, see [OpenSprite from supine to dance](opensprite-rise.md) or [handoff to the MacMimic velocity policy](opensprite-handoff.md).

See the [OpenSprite Motion Controller](opensprite-motion.md) for the combined NablaMimic, XSoma and XMimic application, simulation and Jetson offline replay.

## Setup

Use Python 3.12 on an Apple silicon Mac with Metal, Xcode Command Line Tools and uv. Run the commands from this checkout. The Mac scripts use the source tree directly. The upstream Python package installs NablaPO separately.

| Checkout | Tested revision | Default location |
|---|---|---|
| [XMimic](https://github.com/TonyInvent/xmimic-mac-open-sprite) | db1d82e | `../xmimic-open-sprite` |
| [XSoma](https://github.com/TonyInvent/xsoma-opensprite) | 9008122 | `../xsoma-open-sprite` |
| [MacMimic](https://github.com/TonyInvent/MacMimic) | 8b3b06b | `~/mac_mimic` |
| [OpenSprite-SuperMimic](https://github.com/BeijingDynamics/OpenSprite-SuperMimic) | bc570e2 | `~/mac_mimic/data/OpenSprite-SuperMimic` |

For a fresh workspace, clone the dependencies into the locations above. If you already use these checkouts, keep your changes and verify the required modules and assets are present.

```bash
git clone https://github.com/TonyInvent/xmimic-mac-open-sprite.git ../xmimic-open-sprite
git clone https://github.com/TonyInvent/xsoma-opensprite.git ../xsoma-open-sprite
git clone https://github.com/TonyInvent/MacMimic.git "$HOME/mac_mimic"
mkdir -p "$HOME/mac_mimic/data"
git clone https://github.com/BeijingDynamics/OpenSprite-SuperMimic.git "$HOME/mac_mimic/data/OpenSprite-SuperMimic"
```

XMimic loads the reference bank and XSoma generates the 33-body Metal shader. MacMimic supplies the native scene and controls. The retargeting tools use a separate MuJoCo version. Create two environments in a fresh setup.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-mac.txt
up="$HOME/mac_mimic/data/OpenSprite-SuperMimic"
uv venv --python 3.12 "$up/.venv-umr"
umr="$up/.venv-umr/bin/python"
uv pip install --python "$umr" -r requirements-retarget-mac.txt
mkdir -p runs
```

MacMimic’s data script downloads the G1 description, meshes and CSVs. Its converter builds the free-base MJCF. Skip these commands if the assets already exist. LAFAN1 is subject to the [source terms](../THIRD_PARTY_NOTICES.md).

```bash
bash "$HOME/mac_mimic/tools/download_data.sh"
"$umr" "$HOME/mac_mimic/tools/urdf_to_mjcf.py"
export LAFAN1_G1_DIR="$HOME/mac_mimic/data/lafan1_g1"
```

The converter checks every CSV against the pinned upstream SHA-256 manifest. To fetch the exact pinned revision separately, install the Hugging Face CLI and use `bash scripts/download_lafan1.sh "$PWD/data/lafan1_g1"` and `export LAFAN1_G1_DIR="$PWD/data/lafan1_g1"`. The Mac setup also accepts existing local paths via XMIMIC_ROOT, XSOMA_ROOT and MACMIMIC_ROOT.

## Complete LAFAN1 run on OpenSprite v5

The input is all 40 uncut G1 recordings pinned by `scripts/lafan1_g1.sha256`. The recordings contain 264,705 source samples at 30 Hz. Each clip has its own 50 Hz grid with the final source timestamp excluded, following NablaPO. The resulting bank has 441,120 poses and 441,080 within-clip control transitions. Keep the source and derived motion files local. The original data carries the LAFAN1 CC BY-NC-ND 4.0 notice in the download script.

The converter adapts the MacMimic G1 inverse kinematics solver to the OpenSprite skeleton. It fits ankle and torso orientation, scales stride by leg length, and tracks elbows and wrists with the target link lengths. The two added head axes stay at rest. The packer limits joint angles and speeds, projects self contacts apart, and fits pelvis height above the collision primitives. It also corrects short left arm contacts in run2_subject1 and walk3_subject4 at fixed frame indices in the pinned recordings. The quality report records fit errors, corrections and residual overlap. Passing these checks does not establish dynamic feasibility.

Run these commands from the repository root with the existing MacMimic retarget environment. Without LAFAN1_G1_DIR the converter reads the sibling xmimic-open-sprite checkout under data/lafan1_g1. Set LAFAN1_G1_DIR to use another verified copy. Keep the bank unchanged for the duration of a run.

```bash
umr="$HOME/mac_mimic/data/OpenSprite-SuperMimic/.venv-umr/bin/python"
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$umr" scripts/retarget_lafan40.py
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$umr" scripts/pack_lafan40.py
.venv/bin/python -m pytest -q test_task.py -k lafan40
mkdir -p runs
/usr/bin/caffeinate -i bash scripts/train_lafan40.sh > runs/lafan40.log 2>&1
```

The resolved config inherits the shipped LAFAN1 recipe. OpenSprite uses its own robot, controls and reference bodies, the Metal forest backend, and reverse-pass recomputation. Training starts from seed 0 with 2,048 environments and horizon 64. The 2,000-update budget keeps the original schedule. The run writes an EMA policy every 10 updates and a full checkpoint every 20 updates, retaining hard links under `runs/lafan40/full_archive` when the trainer rotates recovery files. The log uses zero-based update numbers. To restart an interrupted process with a recovery checkpoint, pass `--resume`. To repeat only the final evaluation after training, pass `--evaluate`.

Each of the 40 training references is evaluated from its first frame in CPU MuJoCo with noise off. A height or tilt termination ends that attempt. The remaining reference steps contribute zero reward. The final EMA report lives in `runs/lafan40/eval_002000/evaluation.json`. The ONNX policy embeds the reference codes, and its separate closed-loop results live in `runs/lafan40/onnx/replay.json`. The file `runs/lafan40/summary.json` is written after both evaluations. This protocol measures in-sample tracking in simulation.

### Recreate the featured comparison

The training script evaluates update 2,000 automatically. To inspect update 1,500, use the retained EMA file in the same run. The renderer checks the ONNX and reference hashes and expects all 40 attempts to reach their last frame. The supplied video uses a particular run. Other runs may have different outcomes. Use FFmpeg with libx264 on PATH, the bundled imageio-ffmpeg executable, or the FFMPEG environment variable.

```bash
py=.venv/bin/python
out=runs/lafan40/eval_001500
"$py" -m sprite.evaluate runs/lafan40 1500
"$py" -m sprite.export "$out" "$out/onnx"
"$py" -m sprite.replay "$out/onnx"
"$py" -m sprite.lafan_video "$out/onnx" --preview
"$py" -m sprite.lafan_video "$out/onnx"
```

The output is `runs/lafan40/eval_001500/onnx/video/opensprite-lafan40.mp4`. Excerpts are selected from the reference alone using joint activity, speed and pelvis height. The [index](../results/lafan40/excerpts.json) gives the output offset, source start and duration in frames at 50 Hz. The cameras track each pelvis separately with matched angles and scales. The numeric position error uses the original world coordinates.

| Time | Chapter | Time | Chapter |
|---|---|---|---|
| 0:00 | Dance | 1:20 | Falls and recoveries |
| 0:40 | Jumps | 2:08 | Running |
| 0:55 | Fighting | 2:24 | Sprints |
| 1:10 | Fighting and sports | 2:32 | Walking |

### Run notes

The featured run used a 48 GB MacBook Pro and took about 9 h 45 min of training time. The initial Metal build exceeded its 32-contact limit in one world after 1,102 updates. We resumed from the full checkpoint at 1,100 with 64 contacts and 320 constraint rows per world. The current code uses that larger capacity from the start and retains overflow checks. Resume restores the model, optimizer, sampler and EMA state. Rollout states and probe history restart. The logged 2,000 updates represent 262,144,000 environment steps.

At update 1,500 the [ONNX simulation](../results/lafan40/replay.json) completed 40/40, with 9.24° mean absolute joint error averaged equally across clips and 1.41 m median final pelvis error. Update 1,000 had the highest mean EMA return among the evaluated checkpoints. At 2,000 the EMA completed 39 clips and the ONNX replay completed 38. The comparison CSV leaves normalized return empty for ONNX and maximum pelvis error empty for EMA. Error statistics for terminated attempts cover only the executed portion.

## Earlier experiments

Pocket Funk and the nine-motion bank use separate local assets. The following tests and commands assume the XMimic Pocket Funk demo and `data/opensprite.npz` are available. Use XMimic’s `python -m xmimic.mac.opensprite` in that checkout to build its nine-clip bank from the local source motions.

### Small-model results

MacBook Pro, Apple silicon, macOS 27.2.1, seed 49, random initialization. No previous policy weights were used. Each deterministic CPU MuJoCo evaluation starts at the first frame of each training clip with no added noise. There are no held-out motions or hardware trials.

| Run | Updates | Total seconds | Selected update | Completed | Mean normalized return |
|---|---:|---:|---:|---:|---:|
| [Pocket Funk](../results/pocket/training.json) | 900 | 237.56 | 700 | 1/1 | 0.9778 |
| [Nine motions](../results/nine/training.json) | 1,200 | 417.26 | 1,200 | 4/9 | 0.5447 |

Times cover configuration, model setup, compilation and training through the final save. The two runs overlapped. CPU evaluation, ONNX export and rendering are separate. The upstream log's GPU field reports the JAX device, which is CPU. The physics backend is Metal. The selected updates maximize mean return among checkpoints saved every 100 updates. Pocket Funk at update 900 scored 0.9762. The zero-residual initial actor lasted 61/975 steps. An earlier 500-update pilot lasted all 975 but drifted 11.29 m. Smaller regression steps, less noise, a shorter replay and a longer gradient window improved tracking together. Their individual effects were not isolated.

The score sums NablaPO tracking rewards including joint-limit and setpoint-rate penalties, divides by maximum reward over the entire clip, then averages clips equally. Crossing 0.25 m in absolute pelvis height error or 0.8 in projected gravity z error ends a clip. The remaining steps contribute zero. Completion alone places no bound on horizontal drift.

The [Pocket Funk checkpoint](../results/pocket/evaluation.json) and [independent ONNX replay](../results/pocket/replay.json) both completed 975 steps. ONNX mean absolute joint error was 3.98 degrees. The Euclidean pelvis error peaked at 22.35 mm and ended at 6.71 mm.

| Joint policy clip | Checkpoint steps | ONNX steps | Total |
|---|---:|---:|---:|
| Straight | 189 | 189 | 399 |
| Left | 105 | 105 | 399 |
| Right | 54 | 54 | 399 |
| Start | 375 | 337 | 399 |
| Stop | 116 | 116 | 399 |
| Clearance walk | 571 | 571 | 571 |
| Neutral stand | 299 | 299 | 299 |
| Standing groove | 615 | 615 | 615 |
| Disco point | 1651 | 1651 | 1651 |

[Checkpoint scores](../results/nine/evaluation.json) · [ONNX rollout errors](../results/nine/replay.json). Both actors failed the five reconstructed locomotion clips. The two inference implementations diverged on the start clip. This experimental joint policy is unsuitable for physical deployment.

### Reproduce the small models

```sh
py=.venv/bin/python
"$py" -m pytest -q test_metal.py test_task.py
"$py" -m sprite.train --out runs/new-dance
"$py" -m sprite.evaluate runs/new-dance 0 100 200 300 400 500 600 700 800 900
"$py" -m sprite.export runs/new-dance/eval_000700 runs/new-pocket
"$py" -m sprite.replay runs/new-pocket
"$py" -m sprite.video runs/new-pocket
"$py" -m sprite.train --config configs/nine.toml --out runs/new-nine
"$py" -m sprite.evaluate runs/new-nine 0 100 200 300 400 500 600 700 800 900 1000 1100 1200
"$py" -m sprite.export runs/new-nine/eval_001200 runs/new-bank
"$py" -m sprite.replay runs/new-bank
"$py" -m sprite.nine_video runs/new-bank
```

Use fresh training directories. Both renderers use Avenir Next and FFmpeg with libx264. The nine-motion renderer also uses Menlo. Pocket Funk requires a complete replay and AAC support. Set FFMPEG to the executable if needed. The optional Warp import messages are expected. MuJoCo reports solver differences while attaching the asset. The scene applies final options after compilation.

## Implementation

NablaMimic 9d6bf3a supplies the configuration chain. The Mac entry point constructs an OpenSprite subclass of NablaPO 0.1.0's tracking task and uses the original Trainer, PODS targets, actor EMA, replay, critic and Muon. The resolved tracking schema retains the built-in dataset label lafan1. The custom task reads only the named OpenSprite bank. JAX runs the networks and kinematics on CPU with the configured precision. NablaEngine 1.0.5 runs forward and adjoint dynamics on Metal. The JAX custom VJP recomputes each step's tape for the adjoint. There is no learned world model. Each control interval uses ten 2 ms substeps. The small-model Mac configurations reduce batch sizes, network widths and horizon, disable probe resets and change noise and learning schedules. The resulting measurements use different tasks and settings from the upstream G1 benchmark.

The ONNX graph embeds the reference encoder outputs and next-frame setpoints. Supply a zero-based global frame index, the current world rotation of waist_yaw_link, and ten 99-value observation rows ordered oldest first. Each row contains 31 joint angles relative to the default pose, 31 joint velocities scaled by 0.2, three pelvis angular velocities scaled by 0.5, three local gravity components and 31 previous residuals. At reset tile the current observation with a zero residual. Feed the action output back into history. The ctrl output already contains the next pose plus 0.25 times the residual. The simulator applies motor effort limits. See [replay.py](../sprite/replay.py) for the full input and update order.

Tests compare the JAX kinematics to MuJoCo, check clip boundaries, and compare the Metal forward step and control derivatives on 64 states. Directional derivative errors relative to central differences were 1.36% for the first 32 reference states and 0.87% for 32 elevated states. These checks cover sampled states only.

## Full-size nine-motion run

[nine_g1.toml](../configs/nine_g1.toml) inherits the default G1 recipe shipped with NablaPO 0.1.0 through [lafan1_tracking.toml](../configs/lafan1_tracking.toml). This run has its own directory. The 4/9 result above belongs to the smaller run.

The full-size run uses 2,048 parallel worlds, 64 control steps per window, seed 0, BF16 matrix products, a 32-value latent, actor hidden widths of 2048, 1024, 512 and 256 for both networks, and critic hidden widths of 256 and 128. The default continues windows from the previous end states with no collector replay. PODS fits eight batches of 16,384 rows per update. The official noise, domain randomization and evaluation-guided resets are active. This stage stops at **2,000 total updates**, retaining the G1 learning schedules without compressing their time scales.

The data source is the nine-motion bank, the Metal engine uses forest, and JAX recomputes intermediates on the reverse pass to limit memory. The run logs every update, keeps a light EMA policy every 10 updates and replaces the rolling full recovery checkpoint every 20 updates. The final update always saves both. The test in test_task.py checks all other fields for equality with the shipped recipe. The 31-joint OpenSprite model, reference features, body set, actuator gains and ten physics substeps are still specific to this robot.

Run from the project root with the Mac environment installed. The script starts a fresh run and then evaluates the final EMA actor on CPU MuJoCo, exports ONNX and replays it. The CPU evaluation and export use FP32 inference from the stored weights. Training uses BF16 matrix products.

```sh
/bin/bash scripts/train_nine_g1.sh
```

Training writes runs/nine-g1/log.jsonl. Update indices start at zero. The full checkpoint retains optimizer state and averaged weights. After an interruption, only when the previous process has stopped and a full checkpoint exists, use `/bin/bash scripts/train_nine_g1.sh --resume`. NablaPO recreates the rollout states and probe history on resume, so a restarted trajectory can differ from an uninterrupted one. To evaluate a saved policy, use `.venv/bin/python -m sprite.evaluate runs/nine-g1 250` once actor_000250.npz exists. The final metrics are written to runs/nine-g1/eval_002000/evaluation.json and the separate ONNX replay goes to runs/nine-g1/onnx/replay.json.
