<h1 align="center">OpenSprite Motion Controller v2.1</h1>

<p align="center"><b>Stand up from the floor. Walk with Xbox. Hold A to dance. Walk again.</b><br>
One continuous MuJoCo run with three policies and a virtual Xbox controller.</p>

<p align="center">
  <a href="https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/download/opensprite-motion-v2.1/opensprite-motion-en.mp4">
    <img src="results/controller-v2.1/preview.gif" width="940" alt="English preview of OpenSprite rising, walking, holding A for two seconds, dancing to Pocket Funk and resuming walking. Click to download the full video with sound.">
  </a>
</p>
<p align="center">
  <b><a href="https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/download/opensprite-motion-v2.1/opensprite-motion-en.mp4">▶ Full English video with music · 1:10 · 1080p</a></b><br>
  <b><a href="https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/download/opensprite-motion-v2.1/recovery-comparison-en.mp4">▶ Compare v2 and v2.1 under the same simulated push</a></b><br>
  <a href="docs/jetson-253.md">Offline replay on Jetson 253</a> ·
  <a href="https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/tag/opensprite-motion-v2.1">Download v2.1 models and runtime</a> ·
  <a href="results/controller-v2/recovery/README.md">Training and validation</a>
</p>

**Recovery 09 changes only the rise policy.** The full controller still runs all three skills. NablaMimic stands up from a face-up start, XSoma takes walking commands, and holding A for two seconds at rest starts XMimic’s **Pocket Funk**. After the dance, press LT again to walk. The v2 walking and dance models, wrist gains (Kp 10, Kd 0.50), joint limits and 50 Hz supervisor are unchanged.

**What improved in simulation?** In paired tests with a velocity impulse, OpenSprite reached stable balance in **116/120** trials, up from **98/120** with v2. Without the impulse, it completed **120/120** randomized sequences, up from **113/120**. The comparison video shows one selected MuJoCo trial. [Read the method and results](results/controller-v2/recovery/README.md).

**What remains unresolved?** Simulations restarted from the [recorded hardware failure](results/controller-v2/analysis-00PvNakb/README.md) at 5.2 or 5.4 seconds still failed in all nine conditions at each time. All 720 original sequences finished, but two had self-contact up to 0.311 mm, leaving **718/720** passes on contact and speed checks (v2 passed 720). Ankle excursions reached 2.21°. This release is for offline replay and simulation. It has no CAN or motor output.

**Training on a MacBook Pro (M4 Pro, 48 GB)** took 10 h 8 min 20 s for the original 2,000 updates on 40 LAFAN1 clips. Recovery 09 starts from [v2 update 1,000](docs/opensprite-motion-v2.md#training-and-selection). Collecting 144 synthetic rollouts took 11 s. The ten-generation search over 2,100 rollouts took 130.4 s. These timings exclude fitting and validation. The reused walking and dance policies originally took 2 min 6 s and 2 min 30 s to train.

[![English control flow for the three policies and the Xbox transitions](results/controller/architecture.svg)](results/controller/architecture.svg)

[Supervisor](motion_controller/core.py) · [720 trial records](results/controller-v2.1/trials.jsonl) · [Validation](results/controller-v2.1/validation.json) · [Release checksums](results/controller-v2.1/SHA256SUMS) · [Credits](THIRD_PARTY_NOTICES.md)

Earlier work · [Controller v2](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/tag/opensprite-motion-v2) · [v2 training](docs/opensprite-motion-v2.md) · [Controller v1](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/tag/opensprite-motion-v1) · [v1 guide](docs/opensprite-motion.md) · [Rise study](docs/opensprite-rise.md) · [Handoff experiment](docs/opensprite-handoff.md)

---

<h2 align="center">NablaMimic · OpenSprite on Apple silicon</h2>

<p align="center"><b>One policy completed all 40 LAFAN1 motions in MuJoCo.</b><br>
We trained the policy in the video from scratch in <b>7 h 14 min</b> on a <b>MacBook Pro (M4 Pro, 48 GB)</b>.</p>

<p align="center">
  <a href="https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/download/opensprite-lafan40-v1/opensprite-lafan40.mp4">
    <img src="results/lafan40/preview.gif" width="940" alt="OpenSprite dances, falls and stands back up, then sprints. Blue shows the reference. White shows a closed-loop ONNX rollout. Click to download all 40 excerpts.">
  </a>
</p>

<p align="center">
  <b><a href="https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/download/opensprite-lafan40-v1/opensprite-lafan40.mp4">▶ Download the full video · 3:20 · 1080p at 50 fps</a></b><br>
  <a href="https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/tag/opensprite-lafan40-v1">Chapters &amp; release notes</a> ·
  <a href="docs/opensprite-mac.md">Run on a Mac</a> ·
  <a href="results/lafan40/comparison.csv">Per-motion results</a>
</p>

The video shows real-time excerpts from every recording. Jump to **1:20** for six falls and recoveries or **2:24** for sprints. The blue robot follows the reference. The white robot runs the policy in closed-loop simulation. Each camera follows its own robot at the same angle and scale. The readout tracks their actual separation in world coordinates.

### How long does training take on a MacBook Pro?

**Try one motion in about 4 minutes.** Once the [Mac setup](docs/opensprite-mac.md#setup) and motion data were ready, the smaller [Pocket Funk experiment](docs/opensprite-mac.md#reproduce-the-small-models) took 3 min 58 s for 900 updates, including compilation and the final save. You can use it to try training a simulated robot on a laptop before committing to an overnight run.

**For all 40 motions, budget about 10 hours on this Mac.** The full run took **9 h 45 min** of training and just under 10 hours from launch through final ONNX replay, including one [restart](docs/opensprite-mac.md#run-notes). Allow extra time for setup, motion retargeting and video rendering.

We used an Apple M4 Pro with a 14-core CPU, 20-core GPU and 48 GB of unified memory. JAX ran the networks on the CPU. NablaEngine ran physics and gradients on the integrated GPU through Metal. No external GPU or cloud instance was needed.

### The 40-motion run

We retargeted all 2.45 hours of LAFAN1 from the 29-joint G1 to the 31-joint OpenSprite v5. Training used 2,048 parallel environments and 64-step differentiable rollouts. Times below are cumulative training times recorded at each checkpoint, rounded to the nearest minute.

| Update | Training time | EMA completion | ONNX completion | Mean EMA return |
| ---: | ---: | ---: | ---: | ---: |
| 400 | 1 h 55 min | 32/40 | — | 0.670 |
| 1,000 | 4 h 46 min | 40/40 | 39/40 | **0.781** |
| **1,500 · video** | **7 h 14 min** | **40/40** | **40/40** | 0.757 |
| 2,000 | 9 h 45 min | 39/40 | 38/40 | 0.771 |

We selected update 1,500 for the video because its exported policy finished all 441,080 control steps. Across the 40 full ONNX rollouts, the mean joint error was **9.24°** and the median final pelvis error was **1.41 m**. Completion means the rollout reached the last frame without crossing the height or tilt thresholds. These tests cover training motions in simulation only.

[Training configuration](configs/opensprite_lafan40.toml) · [ONNX rollout metrics](results/lafan40/replay.json) · [Video excerpt index](results/lafan40/excerpts.json) · [Data and credits](THIRD_PARTY_NOTICES.md)

This fork builds on [SAIL Lab’s NablaMimic](https://github.com/sailab-ai/NablaMimic). The original G1 results and NVIDIA setup follow below.

---

## Upstream NablaMimic on NVIDIA GPUs

<h1 align="center">∇Mimic: Ultra-Efficient Humanoid Control<br>with Differentiable Simulation</h1>

<p align="center"><b>Humanoid motion tracking in minutes, learned from exact simulator gradients.</b></p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.41654"><img alt="Paper" src="assets/badge_arxiv.svg" height="36"></a>
  <a href="https://sailab.ai/nablamimic/"><img alt="Project page" src="assets/badge_page.svg" height="36"></a>
  <a href="https://github.com/sailab-ai/NablaEngine"><img alt="NablaEngine" src="assets/badge_engine.svg" height="36"></a>
  <a href="LICENSE"><img alt="License" src="assets/badge_license.svg" height="36"></a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/results_levels.gif">
    <img src="assets/results_levels_light.gif" width="880" alt="LAFAN1 full-clip return against training time for ∇Mimic, InstantTrack, SuperMimic and PPO, at four return levels: 0.721, 0.866, 0.890 and 0.938">
  </picture>
</p>

∇Mimic (NablaMimic) trains one policy that tracks every LAFAN1 clip on the Unitree G1 from exact simulator gradients.

## 📰 News

- **2026-12-02, 0.3.1:** NablaMimic now runs on ∇PO (NablaPO), our general library for policy learning through
  environment gradients: [project page](https://sailab.ai/nablapo/) · [code](https://github.com/sailab-ai/NablaPO).
  Same configurations and results.
- **2026-12-01, 0.3.0:** the code and configurations of the paper's second version; `configs/lafan1_tracking.toml` is the
  configuration of the results below.
- **2026-11-27:** the paper's second version on [arXiv](https://arxiv.org/abs/2610.41654).
- **2026-11-03, 0.2.0:** default recipe with an EMA actor and learning-rate warmup.
- **2026-10-31, 0.1.0:** first release; paper on arXiv (2026-10-30).

## ⚡ Under 5 minutes on one GPU, and you have a policy

<p align="center">
  <img src="assets/demo_4min.gif" width="744" alt="Four LAFAN1 motions tracked by a policy trained for 4 minutes">
</p>
<p align="center"><sub>4 minutes of training on one RTX PRO 6000. Blue: the reference.</sub></p>

## 🎯 Converged: on the reference

<p align="center">
  <img src="assets/demo_converged.gif" width="800" alt="∇Mimic after 83 minutes and PPO after 6 hours, each with the reference drawn on the robot and live tracking-error bars">
</p>
<p align="center"><sub>∇Mimic, 83 minutes, vs. PPO, 6 hours: after 30 s of dance, 5 cm off vs. 1.9 m.</sub></p>

## ✨ Highlights

- 🚀 **633× faster than PPO** on MuJoCo Warp (est.), 220× on NablaEngine: PPO's 6-hour return in 1.2 minutes.
- ⏱️ **41× faster than SuperMimic**: its reported 3-hour score (0.866) in 4.4 minutes.
- 📈 **+20% higher return** than PPO's plateau: 0.938 vs. 0.782.
- 🧍 **0 falls** on all 40 LAFAN1 clips at 5.3 minutes, every seed.
- 🧮 **Exact gradients, no world-model gradients**, on one GPU with [NablaEngine](https://github.com/sailab-ai/NablaEngine) or MuJoCo Warp.

<sub>LAFAN1, 40 clips, one RTX PRO 6000. Reproduced with this release (3 seeds): 0.721 / 0.866 / 0.890 in 1.5 / 4.4 / 8.5
minutes, plateau 0.937. Details on the [project page](https://sailab.ai/nablamimic/).</sub>

📄 [Paper](https://arxiv.org/abs/2610.41654) · 🌐 [Project page](https://sailab.ai/nablamimic/) · ⚙️ [NablaEngine](https://github.com/sailab-ai/NablaEngine)

## 🛠️ Installation

Linux x86_64, an NVIDIA GPU with a CUDA 12 driver, Python 3.12, and the `nvcc` of a CUDA 12.x toolkit (12.8 or newer
for Blackwell GPUs) for NablaEngine's one-time build.

```bash
git clone https://github.com/sailab-ai/NablaMimic && cd NablaMimic
bash scripts/setup_env.sh      # .venv: pinned nablapo + NablaEngine, patched MuJoCo Warp, Menagerie's G1
source .venv/bin/activate
```

Details: [docs/installation.md](docs/installation.md).

## 🏋️ Training and evaluation

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
bash scripts/download_lafan1.sh && export LAFAN1_G1_DIR=$PWD/data/lafan1_g1    # LAFAN1 (CC BY-NC-ND 4.0)
nablapo-train configs/lafan1_tracking.toml --out runs/lafan1_s0 --set run.seed=0    # the results above
# the paper's v2 configuration: configs/paper/nablamimic_arxiv_v2/lafan1_tracking.toml
nablapo-eval runs/lafan1_s0 --protocol lafan1_nominal_origin
```

## 📚 Documentation

[docs/README.md](docs/README.md).

## 📝 Citation

```bibtex
@article{lu2026nablamimic,
  title   = {$\nabla$Mimic: Ultra-Efficient Humanoid Control with Differentiable Simulation},
  author  = {Lu, Weyl and Chen, Yubei},
  journal = {arXiv preprint arXiv:2610.41654},
  year    = {2026}
}
```

## 📄 License

Apache License 2.0 (`LICENSE`, `NOTICE`); third-party code, models and data: `THIRD_PARTY_NOTICES.md`.
