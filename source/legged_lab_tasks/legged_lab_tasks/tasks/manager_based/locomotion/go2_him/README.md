# Go2 HIM with WMP AMP

The existing `Isaac-Velocity-Rough-Unitree-Go2-HIM-v0` task now trains with the
HIM estimator, depth actor, PPO, and an additional AMP discriminator. Run from
the `legged_lab_tasks` project root with the Isaac Lab environment activated:

```bash
python scripts/rsl_rl/train.py \
  --task Isaac-Velocity-Rough-Unitree-Go2-HIM-v0 --num_envs 128 --headless
```

AMP settings (`amp_cfg` in `agents/rsl_rl_him_cfg.py`) match `WM_loco/wmp_go2/motion.py` and `configs/go2.yaml`:

- Reference directory: `legged_lab_tasks/data/motions/go2_him` (`DEFAULT_MOTION_DIR` in `agents/rsl_rl_him_cfg.py`).
  It holds Go2 motions generated in MuJoCo by WM_loco. The generator ran a joint PD
  controller with Kp 40, Kd 1, the same gains this task sets.

  | File | Motion |
  | --- | --- |
  | `hop1` | 0.5 m gap hops |
  | `hop2` | 0.45 m climb hops |
  | `trot1` | flat trot at 0.6 m/s |
  | `trot2` | stair trot, 0.27 m treads |

  Each file is 501 frames (10 s). All four are sampled according to their
  `MotionWeight`, currently equally weighted. Each file declares its `JointNames`,
  and the loader rejects any other order.
- Each motion state has 30 values: absolute joint positions (12), body-frame
  linear velocity (3), body-frame angular velocity (3), and joint velocities (12).
  Leg order is FR, FL, RR, RL; joint order is hip, thigh, calf. Joint names resolve
  this order independently of the USD articulation/action ordering.
- The discriminator takes two consecutive states (60 inputs) and uses ReLU
  layers of 1024 and 512 units. Reference transitions are interpolated at the
  environment's actual control interval. Terminal states are captured before
  auto-reset; reset poses never become the following frame of a finished episode.
- Shared 30-value running normalization, clipped to `[-10, 10]`; least-squares
  targets +1 for expert and -1 for policy; input-gradient penalty 10; separate
  Adam optimizer with learning rate `1e-4` and weight decay `1e-4`.
- One discriminator update per PPO rollout, batch size up to 1024, replay size
  100000. HIM estimator optimization remains active.

The reward added to the existing task reward is:

```text
AMP = 0.5 * control_dt * max(0, 1 - 0.25 * (D(state, next_state) - 1)^2)
```

At 50 Hz this adds at most **0.01 per step**. The reward manager's
`Episode_Reward/*` metrics describe task rewards; the runner's total episode
reward includes AMP. TensorBoard also records `Loss/amp_reward`,
`Loss/amp_discriminator`, and `Loss/amp_gradient_penalty` alongside HIM losses.

Override the motion directory or AMP weight through Hydra:

```bash
python scripts/rsl_rl/train.py \
  --task Isaac-Velocity-Rough-Unitree-Go2-HIM-v0 --num_envs 128 --headless \
  agent.algorithm.amp_cfg.motion_dir=/absolute/path/to/motions \
  agent.algorithm.amp_cfg.coefficient=0.5
```

Use `agent.algorithm.amp_cfg.enabled=false` for HIM training without AMP. AMP
currently supports single-process training. Checkpoints include the actor,
critic, HIM estimator optimizer, discriminator, AMP normalizer, and AMP optimizer.
Replay is rebuilt after resume, as in WM_loco. Older HIM checkpoints can be loaded;
a warning indicates that their missing AMP learning state is initialized fresh.
Policy inference still uses only the original proprioceptive history and depth
observations; AMP inputs do not become actor or critic inputs.

The default clips are Go2 motions; see `WM_loco/docs/parkour_motions.md`.
Do not point `motion_dir` at WMP's original A1 clips: they store legs in FL, FR, RL, RR
order and would be read with left and right swapped. Those clips are used by the A1 variant
(`Isaac-Velocity-Rough-Unitree-A1-HIM-v0`, `locomotion/a1_parkour`), which sets `amp_motion_joints` to that
order. Foot positions and root
heights are excluded from the discriminator.

The leg actuator is set in `Go2HIMRoughEnvCfg.__post_init__` to match the generator:

- Joint PD gains are Kp 40, Kd 1.
- The DC motor has a 40 Nm effort limit and 45 Nm saturation.
- Velocity limits are 52.4, 30.1 and 30.1 rad/s for hip, thigh and calf.

Thigh and calf reproduce the generator's torque-speed curve exactly. The hip curve
covers the generator's 35 Nm hip curve. Hopping and trotting clips form
a mixed style prior; AMP does not by itself guarantee platform-hopping behavior.
