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

## Layout

```text
scripts/rsl_rl/          train.py, play.py
scripts/tools/           h2_csv_to_npz.py (H2 tracking reference .npz)
scripts/demos/           replay_h2_reference_motion.py
source/rsl_rl/           rsl_rl with the HIM / AMP algorithms (see below)
source/legged_lab_tasks/
  legged_lab_tasks/
    amp/                 AMP: reference motion libraries, discriminators, AMPEnv / ConditionalAMPEnv
    rl/                  AMPHIMPPO / ConditionalAMPHIMPPO and the HIM actor + AMP runner configs
    mdp/                 Isaac Lab velocity terms + the terms used by several tasks (rewards, depth camera, ...)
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
