# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP terms of the locomotion tasks: Isaac Lab's velocity-task terms plus the terms shared by several tasks.

Tasks without terms of their own (Go2 HIM, A1 parkour) use this module as their ``mdp``; the others have an ``mdp``
package that re-exports the shared terms they use.
"""

from isaaclab_tasks.manager_based.locomotion.velocity.mdp import *  # noqa: F401, F403

from .actions import DelayedJointPositionAction, DelayedJointPositionActionCfg  # noqa: F401
from .commands import TerrainAwareVelocityCommand, TerrainAwareVelocityCommandCfg  # noqa: F401
from .curriculums import zero_velocity_command_curriculum  # noqa: F401
from .events import (  # noqa: F401
    lock_joints,
    push_by_setting_xy_velocity,
    randomize_camera_mount,
    randomize_friction_coefficient,
    randomize_pd_gains_and_motor_strength,
    reset_root_state_wmp,
)
from .observations import DepthFrameUpdated, DepthImage, one_step_obs  # noqa: F401
from .rewards import (  # noqa: F401
    ActionSmoothness,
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
from .terminations import root_height_below_env_origin, wmp_amp_fall, wmp_amp_vel_violate  # noqa: F401
from .terrain_masks import terrain_column_mask, terrain_height_map  # noqa: F401
