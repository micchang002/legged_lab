# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP functions for the Unitree H2 HIM locomotion environment.

The rewards are the standard H1 humanoid rewards (available from the base velocity ``mdp``) plus the task-specific
HIM :func:`one_step_obs` observation, the :func:`feet_too_near_humanoid` and :func:`feet_stumble` rewards, the
:func:`lock_joints` and :func:`reset_root_state_per_terrain` events, and the depth camera (:class:`DepthImage`,
:func:`randomize_camera_mount`) and WMP fall / velocity-violation terms shared with Go2 HIM.
"""

from isaaclab_tasks.manager_based.locomotion.velocity.mdp import *  # noqa: F401, F403

from ...go2_him.mdp.commands import TerrainAwareVelocityCommandCfg  # noqa: F401
from ...go2_him.mdp.events import randomize_camera_mount  # noqa: F401
from ...go2_him.mdp.observations import DepthImage  # noqa: F401
from ...go2_him.mdp.terminations import wmp_amp_fall, wmp_amp_vel_violate  # noqa: F401
from .observations import one_step_obs  # noqa: F401
from .rewards import feet_stumble, feet_too_near_humanoid  # noqa: F401
from .events import lock_joints, randomize_pd_gains_and_motor_strength, reset_root_state_per_terrain  # noqa: F401
from .terminations import base_tilt  # noqa: F401
