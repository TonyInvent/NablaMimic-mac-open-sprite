# OpenSprite from a supine start to velocity control

The [MuJoCo handoff](../sprite/handoff.py) uses the existing NablaMimic update 1,500 actor for rising and the MacMimic update 100,000 actor for zero-speed standing and walking. Both networks are loaded before movement. The example uses a scripted virtual Xbox input. It has no hardware transport and does not change the Jetson runtime.

## Run on the Mac

Follow [OpenSprite on Apple silicon](opensprite-mac.md) and use the same rise export as [the dance study](opensprite-rise.md). The velocity release is expected under `~/mac_mimic/policies/opensprite-velocity-100k` with `policy.onnx` and `contract.json`. Use `--velocity PATH` to override the directory. Use a fresh output directory for each study.

```sh
.venv/bin/python -m sprite.handoff_study runs/lafan40/eval_001500/onnx runs/handoff-demo --count 1 --workers 1 --endurance
.venv/bin/python -m sprite.handoff_video runs/handoff-demo
.venv/bin/python -m sprite.handoff_study runs/lafan40/eval_001500/onnx runs/handoff-validation --seed 953100 --count 300 --workers 8 --endurance
.venv/bin/python -m pytest -q test_handoff.py test_rise.py
```

The study saves the seeds and hashes, starting poses, per-trial CSV, summary and the first trajectory. Summary arrays give minimum, median, 95th percentile and maximum. The endurance option repeats sample zero and verifies that every recorded velocity-policy channel matches the shorter run before continuing the analysis. The renderer requires the same macOS fonts and FFmpeg installation as the rise video. It omits 309 seconds of waiting from the video and displays the actual simulation clock.

## Control flow

1. Rise and hold for three seconds using the [A controller](opensprite-rise.md). In addition to the existing upright check, require both feet and no other body touching the ground, base speed below 0.10 m/s and angular speed below 0.35 rad/s for the last 20 policy ticks.
2. Keep the same MuJoCo state, time and actuator dynamics. Initialize the velocity model with ten copies of the current observation and a zero prior action. Continue updating it at 50 Hz with zero velocity commands. Its input has 993 components ordered by observation term. The rise actor uses a different history layout, frame index and waist rotation. Only measured physical state crosses the boundary. Each actor owns its raw action history.
3. Preserve the final applied joint targets from the rise controller, including its gain corrections. For one second interpolate from that fixed target toward each new output of the velocity actor. For normalized time `u`, use `w = u² (3 − 2u)` and `q_target = (1 − w) q_last + w (q_default + 0.25 action)`. An actuator can hold a load with a nonzero difference between its target and its measured angle. Replacing the target with the measured pose drops the proportional contribution to the holding torque. Keep the model effort limits and 26 N·m cap at the 500 Hz simulation step.
4. Continue zero-command standing for at least two more seconds. Allow up to five seconds total from the start of handoff to confirm 20 stable ticks. The remote then requires a fresh centered release followed by a centered LT press. A trigger held through startup cannot authorize motion.
5. Releasing LT, losing the link, receiving a nonfinite request or receiving a sample older than 100 ms revokes permission. The velocity target ramps toward zero and the same actor continues balancing. A reconnection needs a new release and press. A separate operator stop ends the simulation. Loss of balance or an unconfirmed transfer ends that test as a failure. No physical fault response has been qualified here.

The study consumes one input per tick. A missing packet is represented by `None`. Exhausting the iterator ends the recording. The test buffers traces in memory and is intended for finite simulation runs.

## Matched comparison

The exploratory set used seed 832105 and 180 starts. It exposed one slow settling case and large target changes in some two-second transfers. The final set used a separate seed, 953100, with 300 accepted starts and 72 rejected initial placements. The three disturbance levels from the [rise study](opensprite-rise.md) each contributed 100 starts. Friction, delay and fixed orientation bias continue after the rise. Observation noise uses a new stream shared across branches. The inner loop has access to simulator state.

All four variants start from identical standing states. The three comparison branches use copies of the live state and run only the zero-command entry test. Only the selected one-second variant continues on the original state through the full virtual remote sequence. The step metric takes the largest absolute target change across 31 joints and the first 100 policy ticks of each run, including the boundary. A stopped trial contributes the steps available before stopping. This metric is a requested target change before torque limiting, not a measured joint velocity.

| Entry method | Ready | Median peak step | 95th percentile | Worst |
|---|---:|---:|---:|---:|
| Measured pose, 2 s | 6/300 | 15.46° | 27.55° | 33.83° |
| Direct | 300/300 | 33.83° | 34.08° | 34.57° |
| Last applied target, 2 s | 300/300 | 0.71° | 9.48° | 14.66° |
| Last applied target, 1 s | 300/300 | 1.27° | 1.47° | 2.09° |

The one-second variant trades a larger median step for smaller tail values. It overrides the velocity package's two-second pose startup for this specific simulation transition. The 294 unsuccessful pose starts crossed a 33 cm pelvis height or 0.80 pelvis vertical-axis threshold. These results apply to this rise endpoint and controller pair.

The selected controller completed all 300 virtual input sequences without detected self-contact or exceeding a URDF speed rating. Median forward speed was 0.414 m/s for a 0.4 m/s request. Median yaw rate was 0.249 rad/s during the last second of a ramp to 0.4 rad/s. The test checks direction and stopping, not precise tracking. It requires forward speed above 0.2 m/s, yaw rate above 0.1 rad/s, planar speed below 0.08 m/s after release and after link loss, final absolute yaw rate below 0.08 rad/s and no unintended authorization or commands. Speed checks use one-second mean velocities. The 300 starts do not rule out the rare incidents in the separate 9,000-trial rise and dance study.

The endurance trajectory lasts 351.62 seconds, including 342 seconds on the velocity policy. After the initial command sequence and a long idle period, a new authorized request 330.8 seconds into the velocity phase produced a final one-second forward mean of 0.412 m/s before release. The last second averaged 0.0016 m/s planar speed. This is simulated time, not a real-time deadline test.

## Applying the design to the native runtime

A supervisor should own the entire session and select one source of joint targets per cycle. A motion completion event can return to zero-command balance. A remote permission timeout can revoke motion while state estimation and control remain healthy. A feedback deadline failure, operator stop or motor protection event belongs to the independent fault path. The model must never mask such a failure by continually issuing the last target.

The local MacMimic Standing Groove implementation already switches back to the walking actor. Its bounded Xbox and dance trials finish by verifying drive disable. A future native integration needs separate session and skill lifetimes, a bounded log buffer, a validated supine estimator and protection profile, and measured timing for the new actor. The existing upright-only tilt check would reject a supine start. This project leaves shutdown, torque limits, operator disable and timing checks intact. The simulator uses exact contact, height and actuator information that a real system must measure or estimate.

Related examples include [Unitree G1 motion completion and fault transitions](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/deploy/robots/g1_29dof/src/State_Mimic.cpp), [ROS 2 controller switching](https://github.com/ros-controls/ros2_control/blob/master/controller_manager_msgs/srv/SwitchController.srv) and [NVIDIA SONIC with an online motion planner](https://github.com/NVlabs/GR00T-WholeBodyControl).
