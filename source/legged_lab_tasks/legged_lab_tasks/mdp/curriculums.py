# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Curriculum functions shared by the locomotion tasks."""

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def zero_velocity_command_curriculum(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    command_name: str,
    num_steps: int,
    lin_vel_x: tuple[float, float] = (0.0, 1.0),
    rel_standing_envs: float = 0.1,
) -> torch.Tensor:
    """Two-level "Zero Velocity Commands Adaptation" curriculum (RENet Sec. III-C).

    Training starts with the forward-speed range configured on the command term (e.g. ``[0.2, 1.0]``). After
    ``num_steps`` environment steps (``num_steps = iterations * num_steps_per_env``), the range is expanded to
    ``lin_vel_x`` and a fraction ``rel_standing_envs`` of the resampled commands becomes exactly zero, so that the
    zero-command branch of the goal-yaw tracking reward (:func:`track_lin_vel_goal_yaw`) teaches standing still.

    Returns:
        The current curriculum stage (0 or 1), for logging.
    """
    if env.common_step_counter < num_steps:
        return torch.tensor(0.0)
    cfg = env.command_manager.get_term(command_name).cfg
    cfg.ranges.lin_vel_x = lin_vel_x
    cfg.rel_standing_envs = rel_standing_envs
    return torch.tensor(1.0)
