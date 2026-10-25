# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP functions for the Go2 HIM locomotion environment."""

from isaaclab_tasks.manager_based.locomotion.velocity.mdp import *  # noqa: F401, F403

from .commands import TerrainAwareVelocityCommand, TerrainAwareVelocityCommandCfg  # noqa: F401
from .curriculums import zero_velocity_command_curriculum  # noqa: F401
from .events import randomize_camera_mount, reset_root_state_wmp  # noqa: F401
from .observations import DepthImage, one_step_obs  # noqa: F401
from .rewards import (  # noqa: F401
    FeetBelowGap,
    FeetEdge,
    GaitReward,
    ObstacleBoundGait,
    base_height_l2_clipped,
    cheat,
    feet_stumble,
    joint_deviation_l2,
    joint_energy,
    stuck,
    track_lin_vel_goal_yaw,
    track_lin_vel_xy_clipped_exp,
    track_lin_vel_y_exp,
    undesired_contacts_current,
)
from .terrain_masks import terrain_column_mask, terrain_height_map  # noqa: F401
from .terminations import (  # noqa: F401
    root_height_below_env_origin,
    wmp_amp_fall,
    wmp_amp_vel_violate,
)
