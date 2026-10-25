# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""MDP terms of the H2 motion-tracking task: the base velocity ``mdp``, the shared joint-locking and PD-gain
randomization events, and the reference-motion command with its observations, rewards and terminations."""

from isaaclab_tasks.manager_based.locomotion.velocity.mdp import *  # noqa: F401, F403

from legged_lab_tasks.mdp import lock_joints, randomize_pd_gains_and_motor_strength  # noqa: F401

from .commands import MotionCommand, MotionCommandCfg  # noqa: F401
from .observations import *  # noqa: F401, F403
from .rewards import *  # noqa: F401, F403
from .terminations import *  # noqa: F401, F403
