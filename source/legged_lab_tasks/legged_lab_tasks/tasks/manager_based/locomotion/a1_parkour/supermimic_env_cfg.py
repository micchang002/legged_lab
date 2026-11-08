# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A1 parkour task as the SuperMimic simulator (``scripts/supermimic/train_a1_him.py``).

:class:`A1ParkourEnvCfg` with the parts SuperMimic cannot use removed:

- No depth camera. The policy sees a height scan sampled from the terrain height map
  (:mod:`legged_lab_tasks.supermimic.a1_locomotion`), as the ``h2_him`` SuperMimic task.
- No pushes: the push lands on the state after the step, which would be logged as part of the dynamics.
- No AMP in the environment: the training script's ``--amp_coef`` adds the style reward to the analytic heads, from
  states in the reference clips' joint order (``amp_motion_joints``).
- No terrain-specific terms (``collision``, ``feet_stumble``, ``feet_edge``, ``feet_below_gap``, ``cheat`` rewards and
  the ``vel_violate`` termination), so that the environment's reward is the one the analytic heads compute.
- A doubled PhysX collision stack (2**27 B), for the contact peak when the policy updates start.

The height scanner stays: the terrain height map is ray cast against its warp mesh. The task is not registered with
Gym, as it has no rsl_rl runner.
"""

from isaaclab.utils import configclass

from .rough_env_cfg import A1ParkourEnvCfg, A1ParkourEnvCfg_PLAY


def _supermimic(cfg: A1ParkourEnvCfg):
    cfg.scene.depth_camera = None
    cfg.observations.depth = None
    cfg.events.randomize_camera_mount = None
    cfg.events.push_robot = None
    cfg.rewards.collision = None
    cfg.rewards.feet_stumble = None
    cfg.rewards.feet_edge = None
    cfg.rewards.feet_below_gap = None
    cfg.rewards.cheat = None
    cfg.terminations.vel_violate = None
    # When the policy updates start, thousands of robots tumble on the terrain at once and the contacts outgrow the
    # default 2**26 B collision stack (PhysX drops contacts when it overflows).
    cfg.sim.physx.gpu_collision_stack_size = 2**27


@configclass
class A1ParkourSuperMimicEnvCfg(A1ParkourEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _supermimic(self)


@configclass
class A1ParkourSuperMimicEnvCfg_PLAY(A1ParkourEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _supermimic(self)
