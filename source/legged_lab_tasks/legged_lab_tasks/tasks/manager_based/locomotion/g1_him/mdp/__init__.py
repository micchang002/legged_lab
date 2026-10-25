# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP functions for the Unitree G1 HIM locomotion environment.

The rewards are the standard G1 humanoid rewards (inherited from the G1 PPO task, all available from the base velocity
``mdp``), so the only task-specific addition here is the HIM :func:`one_step_obs` observation.
"""

from isaaclab_tasks.manager_based.locomotion.velocity.mdp import *  # noqa: F401, F403

from .observations import one_step_obs  # noqa: F401
