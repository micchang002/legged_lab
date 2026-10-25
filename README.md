# legged_lab_tasks

HIM + AMP locomotion and motion-tracking tasks for Isaac Lab, kept outside the Isaac Lab repository
(generated with `./isaaclab.sh --new`, external project, manager-based, rsl_rl).
Isaac Lab itself (`~/IsaacLab`) stays on upstream `main`; this project only imports from it.

## Tasks

Task IDs are unchanged from when the tasks lived inside Isaac Lab, so existing commands keep working.

| Package (`tasks/manager_based/locomotion/`) | Task IDs (each also has a `-Play-v0` variant) |
| --- | --- |
| `go2_him` | `Isaac-Velocity-Rough-Unitree-Go2-HIM-v0` |
| `a1_him` | `Isaac-Velocity-Rough-Unitree-A1-HIM-v0` |
| `go1_him` | `Isaac-Velocity-Rough-Unitree-Go1-HIM-v0` |
| `g1_him` | `Isaac-Velocity-Rough-G1-HIM-v0` |
| `h2_him` | `Isaac-Velocity-Rough-Unitree-H2-HIM-v0`, `Isaac-Velocity-Flat-Unitree-H2-HIM-v0`, `Isaac-Velocity-Rough-H1Terrain-Unitree-H2-HIM-v0` |
| `h2_track` | `Isaac-Tracking-Flat-Unitree-H2-FlashStep-v0`, `Isaac-Tracking-Flat-Unitree-H2-FlashStepDance-v0` |

`a1_him` and `h2_him` build on `go2_him`, and `h2_track` builds on `h2_him`, through relative imports, so keep
these packages side by side. Robot configurations that are not in `isaaclab_assets` (`H2_CFG`) live in
`legged_lab_tasks/assets/`.

## Layout

```text
scripts/rsl_rl/          train.py / play.py (from the template) + collect_go2_hop_amp.py
scripts/tools/           h2_csv_to_npz.py (H2 tracking reference .npz)
scripts/demos/           replay_h2_reference_motion.py
source/legged_lab_tasks/
  legged_lab_tasks/assets/                     H2_CFG
  legged_lab_tasks/tasks/manager_based/locomotion/<task>/
  test/                                        go2_him / AMP tests
logs/rsl_rl/<experiment>/                      training runs (git-ignored)
patches/isaaclab_upstream_edits.patch          old local edits of Isaac Lab files (see below)
```

## External dependencies

- Isaac Lab at `~/IsaacLab` (conda env `env_isaaclab`).
- The rsl_rl fork at `~/rsl_rl` (installed editable): HIM / AMP algorithms and actors.
- Data outside this repository: H2 USD `~/Downloads/H2/H2.usd`, Go2 AMP clips `~/WM_loco/datasets/go2_him_motions`,
  A1 clips `~/WM_loco/third_party/WMP/datasets/mocap_motions`, H2 clips `~/soma-retargeter/output/h2_retarget`.
- MuJoCo sim2sim: `~/go2_him_sim2sim` reads checkpoints from `logs/rsl_rl/` of this project
  (override with `LEGGED_LAB=/path/to/legged_lab_tasks`).

## Installation

```bash
conda activate env_isaaclab
python -m pip install -e source/legged_lab_tasks
python scripts/list_envs.py            # lists the tasks above
```

## Usage

Run everything from the project root, so that runs are written to `./logs/rsl_rl/`:

```bash
python scripts/rsl_rl/train.py --task Isaac-Velocity-Rough-Unitree-Go2-HIM-v0 --num_envs 4096 --headless
python scripts/rsl_rl/play.py  --task Isaac-Velocity-Rough-Unitree-Go2-HIM-Play-v0 --num_envs 16
python scripts/zero_agent.py   --task Isaac-Velocity-Flat-Unitree-H2-HIM-v0 --num_envs 4
python -m pytest source/legged_lab_tasks/test
```

## History: moving out of Isaac Lab

The tasks were developed inside `~/IsaacLab/source/isaaclab_tasks/.../locomotion/velocity/config/` and moved here
on 2026-10-25. The full previous state of Isaac Lab (these tasks, plus `g1_amp`, `go1_attention`, `ur5_anymal_c`,
`hl_ur5_anymal_c`, `pull_rod`, demo scripts and `policy_demos`) is kept on the Isaac Lab branch `archive/pre-split`.

- The moved tasks resolve to the same environment and agent configurations as before (verified by diffing the
  resolved configs of all 18 task IDs).
- Some of them relied on local edits of shared Isaac Lab files. Those values are now set in the task configs
  (friction randomization in `h2_him`, `g1_him`, `go1_him`; command ranges and hip pose in `go1_him`).
- The other local edits of Isaac Lab files (reward weights of upstream tasks, Franka lift/reach/stack, TacSL demo,
  sim2sim transfer, ...) are in `patches/isaaclab_upstream_edits.patch`; apply them in `~/IsaacLab` with
  `git apply` if needed.
- Module paths in the old runs' `logs/rsl_rl/*/*/params/*.yaml` were rewritten to `legged_lab_tasks...`; the
  originals are in `logs/params_backup_pre_split.tar.gz`.

## Set up IDE (Optional)

To setup the IDE, please follow these instructions:

- Run VSCode Tasks, by pressing `Ctrl+Shift+P`, selecting `Tasks: Run Task` and running the `setup_python_env` in the drop down menu.
  When running this task, you will be prompted to add the absolute path to your Isaac Sim installation.

If everything executes correctly, it should create a file .python.env in the `.vscode` directory.
The file contains the python paths to all the extensions provided by Isaac Sim and Omniverse.
This helps in indexing all the python modules for intelligent suggestions while writing code.

## Setup as Omniverse Extension (Optional)

We provide an example UI extension that will load upon enabling your extension defined in `source/legged_lab_tasks/legged_lab_tasks/ui_extension_example.py`.

To enable your extension, follow these steps:

1. **Add the search path of this project/repository** to the extension manager:
    - Navigate to the extension manager using `Window` -> `Extensions`.
    - Click on the **Hamburger Icon**, then go to `Settings`.
    - In the `Extension Search Paths`, enter the absolute path to the `source` directory of this project/repository.
    - If not already present, in the `Extension Search Paths`, enter the path that leads to Isaac Lab's extension directory directory (`IsaacLab/source`)
    - Click on the **Hamburger Icon**, then click `Refresh`.

2. **Search and enable your extension**:
    - Find your extension under the `Third Party` category.
    - Toggle it to enable your extension.

## Code formatting

We have a pre-commit template to automatically format your code.
To install pre-commit:

```bash
pip install pre-commit
```

Then you can run pre-commit with:

```bash
pre-commit run --all-files
```

## Troubleshooting

### Pylance Missing Indexing of Extensions

In some VsCode versions, the indexing of part of the extensions is missing.
In this case, add the path to your extension in `.vscode/settings.json` under the key `"python.analysis.extraPaths"`.

```json
{
    "python.analysis.extraPaths": [
        "<path-to-ext-repo>/source/legged_lab_tasks"
    ]
}
```

### Pylance Crash

If you encounter a crash in `pylance`, it is probable that too many files are indexed and you run out of memory.
A possible solution is to exclude some of omniverse packages that are not used in your project.
To do so, modify `.vscode/settings.json` and comment out packages under the key `"python.analysis.extraPaths"`
Some examples of packages that can likely be excluded are:

```json
"<path-to-isaac-sim>/extscache/omni.anim.*"         // Animation packages
"<path-to-isaac-sim>/extscache/omni.kit.*"          // Kit UI tools
"<path-to-isaac-sim>/extscache/omni.graph.*"        // Graph UI tools
"<path-to-isaac-sim>/extscache/omni.services.*"     // Services tools
...
```