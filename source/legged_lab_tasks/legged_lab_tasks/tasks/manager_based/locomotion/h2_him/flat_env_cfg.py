# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Flat-ground variant of the H2 HIM (+ AMP) task, for quick tests.

The actor has no depth input: the depth camera, its observation group and its mount randomization are removed, and the
runner uses the plain ``HIMActor`` on the proprioceptive history. The critic height scanner is kept (it reads a
constant on the plane), so the critic observation is identical to the rough task.
"""

from isaaclab.utils import configclass

from . import mdp
from .rough_env_cfg import H2HIMRoughEnvCfg


@configclass
class H2HIMFlatEnvCfg(H2HIMRoughEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # change terrain to flat
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        # no terrain curriculum
        self.curriculum.terrain_levels = None
        # no terrain columns or levels: plain uniform spawn (still facing +X), no level-gated velocity violation.
        # Keep +-0.5 m: the plane envs sit on a 2.5 m grid and +-1 m spawns put neighbouring robots in contact.
        self.events.reset_base.func = mdp.reset_root_state_uniform
        self.events.reset_base.params.pop("terrain_pose_ranges")
        self.events.reset_base.params["pose_range"] = {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (0.0, 0.0)}
        self.terminations.vel_violate = None
        # no depth input (the runner's actor is HIMActor on the "policy" group only)
        self.scene.depth_camera = None
        self.observations.depth = None
        self.events.randomize_camera_mount = None
        # wider backward command range than rough on the plane
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 2.0)


@configclass
class H2HIMFlatEnvCfg_PLAY(H2HIMFlatEnvCfg):
    def __post_init__(self) -> None:
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5

        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 2.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)

        # disable observation noise for play
        self.observations.policy.one_step_obs.params["add_noise"] = False
        # remove disturbance events
        self.events.base_external_force_torque = None
        self.events.push_robot = None
