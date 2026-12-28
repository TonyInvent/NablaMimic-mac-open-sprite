# Third-party notices

The upstream NablaMimic distribution is licensed under the Apache License 2.0 (`LICENSE`, `NOTICE`). It holds configurations, scripts and
documentation; the code is the `nablapo` library (<https://github.com/sailab-ai/NablaPO>, pinned to 0.1.0), whose own
`THIRD_PARTY_NOTICES.md` lists the third-party code it contains, adapts or re-implements (MuJoCo Warp patches, mjlab
constants, BeyondMimic's tracking reward terms and observations, and others). The setup scripts fetch the third-party
code and data below, which are not part of the repository.

## OpenSprite Mac port

The Mac port uses [MacMimic](https://github.com/TonyInvent/MacMimic) and
[OpenSprite-SuperMimic](https://github.com/BeijingDynamics/OpenSprite-SuperMimic) as external dependencies.
The inverse kinematics in [retarget_lafan40.py](scripts/retarget_lafan40.py) adapts TonyInvent’s
[MacMimic solver](https://github.com/TonyInvent/MacMimic/blob/8b3b06bd76daf5848f8d8e398f7a33373b6f5a18/tools/retarget_bones_g1.py)
for the full LAFAN1 recordings, adding per-clip floor alignment and contact penalties.
The adapted solver retains the [GNU Affero General Public License v3](docs/licenses/MacMimic-AGPL-3.0.txt).
See the [Mac guide](docs/opensprite-mac.md) for the XMimic and XSoma adapters.

The comparison video and animated preview show OpenSprite v5 by
[Beijing Dynamics](https://github.com/BeijingDynamics/open_sprite) tracking motions from
[LAFAN1 by Ubisoft La Forge](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)
([CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)), via the
[G1 retargets](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset).
The blue side visualizes the reference after conversion to OpenSprite. The white side shows policy simulation.
The 40-motion comparison release omits the source recordings, motion banks, robot assets and ONNX files with embedded references.

## Motion Controller lab release

The [v2.1 release](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/tag/opensprite-motion-v2.1) fine-tunes the v2 rise policy and reuses the v2 walking and dance models, robot assets and music.

The [v2 release](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/tag/opensprite-motion-v2) retrains the rise, walk and dance policies with the same source projects and music credited below.

The [v1 Motion Controller release](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/tag/opensprite-motion-v1)
uses the OpenSprite v5 model from Beijing Dynamics and the LAFAN1 sources credited above.
Use these artifacts for noncommercial lab evaluation. The package includes the compiled
simulation scene, policy outputs and a rise decoder specialized to 350 time steps of
Supine A. The other 40-motion lookup rows and the source motion recordings are omitted.
The walking policy comes from [XSoma Arm Swing](https://github.com/TonyInvent/xsoma-opensprite/tree/main/results/opensprite/arm-swing).
The dance policy and the video's backing track come from
[XMimic Pocket Funk Floor](https://github.com/TonyInvent/xmimic-mac-open-sprite/tree/main/policies/pocket-funk-floor).
See the [XSoma license](https://github.com/TonyInvent/xsoma-opensprite/blob/main/LICENSE)
and [XMimic notices](https://github.com/TonyInvent/xmimic-mac-open-sprite/blob/main/THIRD_PARTY_NOTICES.md).
The repository software license does not replace the terms of the source datasets or robot assets.

## Code and models

### MuJoCo Menagerie, Unitree G1 (BSD 3-Clause License, Unitree Robotics)

<https://github.com/google-deepmind/mujoco_menagerie>, `unitree_g1/` at commit `f3b6013`; fetched by
`scripts/setup_menagerie.sh`, not shipped. Licence of `unitree_g1/`:

```
Copyright (c) 2016-2023 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics")
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### nablapo and NablaEngine

Separate packages, licensed under the Apache License 2.0 with their own notices: `nablapo` 0.1.0
(<https://github.com/sailab-ai/NablaPO>) and NablaEngine 1.0.5 (<https://github.com/sailab-ai/NablaEngine>, distribution
`nablaengine`); installed by `scripts/setup_env.sh` from PyPI, not shipped here.

## Data (never redistributed)

- **LAFAN1** (Ubisoft La Forge), licensed CC BY-NC-ND 4.0, and its Unitree G1 retargets in the Hugging Face dataset
  `lvhaidong/LAFAN1_Retargeting_Dataset`: downloaded by `scripts/download_lafan1.sh`. The repository contains only
  their SHA-256 checksums (`scripts/lafan1_g1.sha256`). The dataset's repository (at the revision the script pins)
  declares the BSD 3-Clause License in its `LICENSE` file ("Copyright (c) 2016-2024 HangZhou YuShu TECHNOLOGY CO.,LTD.
  ("Unitree Robotics")"), and its dataset card states that LAFAN1 is licensed under the Creative Commons
  Attribution-NonCommercial-NoDerivatives 4.0 International Public License; the card's metadata names no licence.

## Methods followed

The configurations use the methods of these published works (the library code cites them in its docstrings): SuperMimic (Liao et al. 2026, arXiv:2610.28480;
environment, actor, reset sampling), PODS (Zamora Mora et al. 2021, "PODS: Policy Optimization via Differentiable
Simulation"; action targets), BeyondMimic (Liao et al. 2025, arXiv:2508.08241; reward, observations), BlinkMimic (Chen
2026, <https://github.com/fuyichen0725/blinkmimic>; Muon on the actor, the early learning-rate boost and the
evaluation-guided resets) and InstantTrack (<https://github.com/Huy-Quang-Dao/instantTrack>; policy averaging and
residual actions).

## Jetson runtime sources

The [runtime](runtime/README.md) includes adapted XSoma and XMimic sources. See the [GNU Affero General Public License v3](runtime/native/reference/LICENSE) distributed with the reference code.

- [XSoma at 82aa769](https://github.com/TonyInvent/xsoma-opensprite/tree/82aa769e9fe203b61a61291d9de898e53a4986eb/jetson/runtime/native/src) supplies the transport targeted by the two patches. The numerical subset in `runtime/native/reference/xsoma_pd.hpp` replaces device I/O with in-memory targets. The policy, feedback, gamepad and protection headers also come from XSoma. Local changes include the operator stop timing, continuous sessions and ankle command preview.
- The XMimic Pocket Funk runtime supplies the IMU headers, sling and Pocket Funk code, gamepad and policy regression tests, and reviewed hardware tables. Adaptations include episode reset, history access and continuous operation.
- The motion supervisor follows the NablaMimic release controller. Model assets and release notices are distributed in the [v2.1.1 release](https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/tag/opensprite-motion-v2.1.1).
