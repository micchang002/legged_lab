# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""H2 HIM rough-terrain task as the SuperMimic simulator (``scripts/supermimic/train_h2_him.py``).

:class:`H2HIMRoughEnvCfg` with the parts SuperMimic cannot use removed:

- No depth camera. The policy sees a height scan sampled from the terrain height map
  (:mod:`legged_lab_tasks.supermimic.locomotion`), which imagined rollouts can query at predicted poses; distilling it
  into a depth policy is a later step.
- No pushes: the push lands on the state after the step, which would be logged as part of the dynamics.
- No AMP: SuperMimic trains on the analytic task reward only, so the AMP fields are unused.

The height scanner stays: the terrain height map is ray cast against its warp mesh. The task is not registered with
Gym, as it has no rsl_rl runner.
"""

from isaaclab.utils import configclass

from .rough_env_cfg import H2HIMRoughEnvCfg, H2HIMRoughEnvCfg_PLAY, _use_h1_terrain


def _supermimic(cfg: H2HIMRoughEnvCfg):
    cfg.scene.depth_camera = None
    cfg.observations.depth = None
    cfg.events.randomize_camera_mount = None
    cfg.events.push_robot = None


@configclass
class H2HIMSuperMimicEnvCfg(H2HIMRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _supermimic(self)


@configclass
class H2HIMSuperMimicEnvCfg_PLAY(H2HIMRoughEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _supermimic(self)
        # play with the training command ranges (the h2_him play configuration narrows lin_vel_x to 0.5-1.0 m/s)
        self.commands.base_velocity.ranges = H2HIMRoughEnvCfg().commands.base_velocity.ranges


@configclass
class H2HIMSuperMimicH1TerrainEnvCfg(H2HIMSuperMimicEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _use_h1_terrain(self)


@configclass
class H2HIMSuperMimicH1TerrainEnvCfg_PLAY(H2HIMSuperMimicEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _use_h1_terrain(self, num_rows=5, num_cols=5, curriculum=False)
