# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP functions for the Unitree H2 HIM locomotion environment.

The rewards are the standard H1 humanoid rewards (available from the base velocity ``mdp``) plus the task-specific
HIM :func:`one_step_obs` observation, the :func:`feet_too_near_humanoid` and :func:`feet_stumble` rewards, the
:func:`reset_root_state_per_terrain` event, and the terms shared with the other tasks (:mod:`legged_lab_tasks.mdp`):
the depth camera (:class:`DepthImage`, :func:`randomize_camera_mount`), joint locking and PD-gain randomization, and the
WMP fall / velocity-violation terminations.
"""

from isaaclab_tasks.manager_based.locomotion.velocity.mdp import *  # noqa: F401, F403

from legged_lab_tasks.mdp import (  # noqa: F401
    DepthImage,
    TerrainAwareVelocityCommandCfg,
    lock_joints,
    randomize_camera_mount,
    randomize_pd_gains_and_motor_strength,
    wmp_amp_fall,
    wmp_amp_vel_violate,
)

from .observations import one_step_obs  # noqa: F401
from .rewards import feet_stumble, feet_too_near_humanoid  # noqa: F401
from .events import reset_root_state_per_terrain  # noqa: F401
from .terminations import base_tilt  # noqa: F401
