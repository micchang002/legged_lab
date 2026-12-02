# legged_lab_tasks

HIM + AMP locomotion and motion-tracking tasks for Unitree robots (Go2, A1, Go1, H2) in Isaac Lab, trained with
rsl_rl.

## Requirements

| Component | Version |
| --- | --- |
| Isaac Sim | 5.1.0 |
| Isaac Lab | commit [`f4aa17f87e2`](https://github.com/isaac-sim/IsaacLab/commit/f4aa17f87e2e5db5484f0b5974918573e8918ce2) (branch `archive/main-2.x`, version 2.3.2) |
| Python | 3.11 |
| PyTorch | 2.7.0 (CUDA 12.8), installed with Isaac Lab |
| rsl_rl | 5.4.0 with HIM / AMP additions, included in `source/rsl_rl/` |

Tested on Ubuntu with an RTX 3090 (driver 580).

## Installation

1. Install Isaac Sim and Isaac Lab (see the
   [Isaac Lab pip installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/pip_installation.html)):

   ```bash
   conda create -n env_isaaclab python=3.11 -y
   conda activate env_isaaclab
   pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com

   git clone https://github.com/isaac-sim/IsaacLab.git
   cd IsaacLab
   git checkout f4aa17f87e2
   ./isaaclab.sh --install
   cd ..
   ```

   Isaac Lab is used unmodified. Its current `main` (3.x) is not compatible; use the commit above.

2. Install this project in the same environment. Install `source/rsl_rl` after Isaac Lab, so it replaces the
   `rsl-rl-lib` that Isaac Lab installs:

   ```bash
   git clone https://github.com/micchang002/legged_lab_tasks.git
   cd legged_lab_tasks
   pip install -e source/rsl_rl -e source/legged_lab_tasks
   python scripts/list_envs.py            # lists the tasks below
   ```

## Tasks

| Package (`tasks/manager_based/locomotion/`) | Task IDs (each also has a `-Play-v0` variant) | Iterations |
| --- | --- | --- |
| `go2_him` | `Isaac-Velocity-Rough-Unitree-Go2-HIM-v0` | 15000 |
| `a1_parkour` | `Isaac-Velocity-Rough-Unitree-A1-HIM-v0` | 15000 |
| | `Isaac-Velocity-Rough-Unitree-A1-HIM-GRU-v0` (same, with Extreme Parkour's recurrent depth encoder) | 15000 |
| `go1_him` | `Isaac-Velocity-Rough-Unitree-Go1-HIM-v0` | 5000 |
| `h2_him` | `Isaac-Velocity-Rough-Unitree-H2-HIM-v0`, `Isaac-Velocity-Rough-H1Terrain-Unitree-H2-HIM-v0` | 5000 |
| | `Isaac-Velocity-Flat-Unitree-H2-HIM-v0` | 1500 |
| `h2_track` | `Isaac-Tracking-Flat-Unitree-H2-FlashStep-v0`, `Isaac-Tracking-Flat-Unitree-H2-FlashStepDance-v0` | 10000 |

Go2, A1 and the H2 tasks train with AMP: Go2 / A1 with `AMPHIMPPO`, the H2 tasks with `ConditionalAMPHIMPPO`
(discriminator conditioned on each robot's motion class); Go1 trains with plain `HIMPPO`.

## Training and evaluation

Run from the project root; runs are written to `logs/rsl_rl/<experiment>/<date_time>/`:

```bash
python scripts/rsl_rl/train.py --task Isaac-Velocity-Rough-Unitree-Go2-HIM-v0 --num_envs 4096 --seed 42 --headless
python scripts/rsl_rl/play.py  --task Isaac-Velocity-Rough-Unitree-Go2-HIM-Play-v0 --num_envs 16
```

`play.py` loads the latest checkpoint of the task's experiment (`--load_run` / `--checkpoint` select another) and
exports the policy to `exported/` in the run folder. Resume training with `--resume --load_run <date_time>`.

GPU physics is not bit-exact across GPUs and driver versions, so the same seed gives similar, not identical,
training curves on other machines.

Other scripts:

```bash
python scripts/zero_agent.py --task Isaac-Velocity-Flat-Unitree-H2-HIM-v0 --num_envs 4    # check an environment
python scripts/demos/replay_h2_reference_motion.py --csv <clip.csv>                     # view an H2 reference clip
python -m pytest source/legged_lab_tasks/test source/rsl_rl/tests
```

## SuperMimic

`scripts/supermimic/` trains policies with SuperMimic (arXiv 2610.28480): a differentiable world model fit to the
simulator's transitions, and a policy trained by backpropagation through imagined rollouts, with the task's reward,
observation and termination written as analytic heads. It is ported from
[supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) (MIT, Chong Zhang).

| Task | Train | Play | Check the analytic heads |
| --- | --- | --- | --- |
| `h2_track` | `train.py` (`--clip`) | `play.py` | `check_mdp.py` |
| `h2_him` | `train_h2_him.py` (`--terrain wmp\|h1`) | `play_h2_him.py` | `check_h2_him_mdp.py` (`--terrain`) |
| `a1_parkour` | `train_a1_him.py` (`--amp_coef` > 0 adds the AMP style reward) | `play_a1_him.py` | `check_a1_him_mdp.py` |

Run from the project root with `python -u` so the progress prints appear as they happen; runs are written to
`logs/supermimic/<experiment>/<date_time>/` (a checkpoint every 2000 iterations, and `last.pt`):

```bash
python -u scripts/supermimic/train_a1_him.py --headless --amp_coef 1.0 --experiment a1_him_amp
python -u scripts/supermimic/play_a1_him.py --checkpoint logs/supermimic/a1_him_amp/<date_time>/last.pt
python -u scripts/supermimic/check_a1_him_mdp.py --headless
```

- Resume training with `--resume <checkpoint>`.
- The play scripts use the task's play configuration with the deterministic policy, and report the fraction of envs
  that reach the timeout (or the end of the clip), the termination causes and the mean reward terms. `--video`
  (locomotion tasks) records the first episode of env `--video_env` to `<checkpoint>_env<video_env>.mp4`.
- The check scripts step the environment with random actions and compare the analytic heads with the environment's
  observation, reward, termination and contact sensor.
- `plot_vs_ppo.py --supermimic <run> --ppo <run>` plots an `h2_track` SuperMimic run against a PPO run of the same
  task, to `<supermimic run>/vs_ppo.png`.

## Layout

```text
scripts/rsl_rl/          train.py, play.py
scripts/supermimic/      SuperMimic train / play / check scripts per task, plot_vs_ppo.py
scripts/tools/           h2_csv_to_npz.py (H2 tracking reference .npz)
scripts/demos/           replay_h2_reference_motion.py
source/rsl_rl/           rsl_rl with the HIM / AMP algorithms (see below)
source/legged_lab_tasks/
  legged_lab_tasks/
    amp/                 AMP: reference motion libraries, discriminators, AMPEnv / ConditionalAMPEnv
    rl/                  AMPHIMPPO / ConditionalAMPHIMPPO and the HIM actor + AMP runner configs
    mdp/                 Isaac Lab velocity terms + the terms used by several tasks (rewards, depth camera, ...)
    supermimic/          SuperMimic: world model, policy, critic, replay buffer, torch FK, and the analytic heads
                         of h2_track (mdp.py), h2_him (locomotion.py) and a1_parkour (a1_locomotion.py)
    terrains/            WMP a1_amp terrain curriculum (Go2, A1) and its height-field helpers
    assets/              H2_CFG
    data/                robot USD and reference motions (sources and licenses in its README)
    tasks/manager_based/locomotion/<task>/
      __init__.py        Gym registration
      *_env_cfg.py       environment config, plus the task's joint sets and reference clips
      agents/            RSL-RL runner config
      mdp/               task-specific terms, re-exporting the shared ones it uses (Go2 and A1 have none
                         and use legged_lab_tasks.mdp directly)
  test/
logs/rsl_rl/<experiment>/                      training runs (git-ignored)
logs/supermimic/<experiment>/                  SuperMimic training runs (git-ignored)
```

Shared code lives in the package-level modules above, and each task's configuration is written out in full. The
only task-to-task import is `h2_track` reusing the `h2_him` actor settings and observation-noise scales.

## rsl_rl

`source/rsl_rl/` is [leggedrobotics/rsl_rl](https://github.com/leggedrobotics/rsl_rl) at commit `afa0cb0` (v5.4.0)
with these additions: `HIMPPO` and `AMPPPO` (`algorithms/`), `HIMActor` and `HIMDepthActor` (`models/`), the HIM
estimator and AMP discriminator (`modules/`), and the HIM rollout storage and AMP replay buffer (`storage/`). The
package keeps the name `rsl-rl-lib`. It is licensed under BSD-3-Clause (`source/rsl_rl/LICENSE`).

## Data

The H2 USD and all AMP / tracking reference clips are in `source/legged_lab_tasks/legged_lab_tasks/data/`, and the
code finds them through `legged_lab_tasks.data.DATA_DIR`. No downloads are needed. Sources and licenses are listed in
[its README](source/legged_lab_tasks/legged_lab_tasks/data/README.md).

## License

BSD-3-Clause, see [LICENSE](LICENSE). The vendored rsl_rl and the data have their own licenses, listed above.

## Code formatting

```bash
pip install pre-commit
pre-commit run --all-files
```

## Training log

One row per run, with the run folder's date; iterations are the last saved checkpoint. Add the comments after
evaluating the policy.

| Date | Trainer | Experiment | Run | Iterations | Comments |
| --- | --- | --- | --- | --- | --- |
| 2026-06-07 | rsl_rl | `h2_him_rough` | `2026-06-07_15-30-35` | 600 | |
| 2026-06-07 | rsl_rl | `h2_him_rough` | `2026-06-07_16-01-16` | 3000 | |
| 2026-06-07 | rsl_rl | `h2_him_rough` | `2026-06-07_20-24-14` | 3000 | |
| 2026-09-28 | rsl_rl | `go2_him_rough` | `2026-09-28_17-21-17` | 6000 | |
| 2026-09-30 | rsl_rl | `a1_him_rough` | `2026-09-30_02-17-53` | 10900 | |
| 2026-10-10 | rsl_rl | `h2_him_rough` | `2026-10-10_14-37-09` | 1500 | |
| 2026-10-11 | rsl_rl | `h2_him_rough_h1_terrain` | `2026-10-11_11-27-45` | 2500 | |
| 2026-10-11 | rsl_rl | `h2_him_rough_h1_terrain` | `2026-10-11_14-20-02` | 2500 | |
| 2026-10-11 | rsl_rl | `h2_track_flash_step` | `2026-10-11_16-03-49` | 4500 | |
| 2026-10-11 | rsl_rl | `h2_track_flash_step` | `2026-10-11_16-26-48` | 1000 | |
| 2026-10-11 | rsl_rl | `h2_track_flash_step_dance` | `2026-10-11_18-56-27` | 5500 | |
| 2026-10-26 | rsl_rl | `a1_him_rough` | `2026-10-26_16-26-08` | 4400 | |
| 2026-10-26 | rsl_rl | `a1_him_rough` | `2026-10-26_17-29-04` | 12800 | |
| 2026-10-29 | rsl_rl | `a1_him_rough` | `2026-10-29_20-53-13` | 3000 | |
| 2026-10-30 | rsl_rl | `a1_him_rough` | `2026-10-30_08-38-13` | 9000 | |
| 2026-10-30 | supermimic | `h2_track_flash_step` | `2026-10-30_20-36-38` | 2000 | |
| 2026-10-30 | supermimic | `h2_track_screencast_1038` | `2026-10-30_23-04-28` | 2000 | |
| 2026-10-31 | supermimic | `h2_him_rough` | `2026-10-31_19-06-17` | 20000 | |
| 2026-11-01 | supermimic | `h2_him_rough_h1_terrain` | `2026-11-01_02-58-02` | 14000 | |
| 2026-11-01 | supermimic | `a1_him_rough` | `2026-11-01_11-44-00` | 8000 | |
| 2026-11-01 | supermimic | `a1_him_amp` | `2026-11-01_15-14-33` | 6000 | First SuperMimic + AMP try, stopped at 6650 (last ckpt 6000), 1.85 h. Same args as 19-29-59 but my own style formula coef*dt/(1+0.25(d-1)^2) (2-2.7x flatter than a1_parkour), 1 D update/iter (half a1_parkour's rate), critic 256-128, no WM contact head. Train @4.6-6.6k: terrain 4.6, timeout 34% / base_contact 45% / fallen 21%, vel err xy 0.21 yaw 0.20. Analysis: D not saturated; clips mix trot+pronk at fixed speeds so the policy blends gaits; style ~8% of actor grad. Superseded by 19-29-59. Eval: |
| 2026-11-01 | supermimic | `a1_him_amp` | `2026-11-01_19-29-59` | 20000 | SuperMimic + AMP (coef 1.0, a1_parkour style formula and D rate, D lr 1e-4), critic 512-256-128, WM base-contact head; 6.6 h. Train @18-20k: terrain 5.7, timeout 66% / base_contact 22% / fallen 12%, vel err xy 0.23 yaw 0.26; imagined survival 0.98 vs real 0.66, contact head recall 28%. Eval: |
| 2026-11-08 | supermimic | `h2_style_loco` | `2026-11-08_18-44-44` | 20000 | `train_style_loco.py --robot h2 --amp_coef 1.0`: the a1_him_amp 19-29-59 network and trainer on H2 / h2_him_rough terrain (wmp_go1), discriminator conditioned on the terrain's motion class (walk_forward / stair_up / cross_gap), a_prev in the WM context, termination penalty on the soft (contact-head) termination; 8.9 h. Train @18-20k: terrain 5.3, timeout 70% / fallen 16% / base_tilt 11% / base_contact 4%, vel err xy 0.51 yaw 0.56; imagined survival 0.98, contact head recall 28%; style reward walk 0.17 / stair 0.24 / gap 0.26. Eval (`record_style_loco.py`, level 5, vx 0.8 m/s, 20 s): 9/11 terrains on the first try, bream on the 2nd, stepping_one_bridge fell in 5/5. |
