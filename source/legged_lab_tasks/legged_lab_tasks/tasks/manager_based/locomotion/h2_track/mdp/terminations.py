# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Motion-tracking terminations (BeyondMimic): the end of the clip, and losing track of the anchor or extremities."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .commands import MotionCommand


def motion_end(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """The env has reached the last reference frame (use as a time-out)."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    return command.time_steps >= command.motion.num_frames - 1


def bad_anchor_pos_z(env: ManagerBasedRLEnv, command_name: str, threshold: float) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return torch.abs(command.anchor_pos_w[:, 2] - command.robot_anchor_pos_w[:, 2]) > threshold


def bad_anchor_ori(env: ManagerBasedRLEnv, command_name: str, threshold: float) -> torch.Tensor:
    """The z component of the projected gravity of the anchor differs from the reference by more than ``threshold``."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    gravity = torch.tensor([0.0, 0.0, -1.0], device=env.device).expand(env.num_envs, 3)
    ref = math_utils.quat_apply_inverse(command.anchor_quat_w, gravity)
    robot = math_utils.quat_apply_inverse(command.robot_anchor_quat_w, gravity)
    return torch.abs(ref[:, 2] - robot[:, 2]) > threshold


def bad_body_pos_z(
    env: ManagerBasedRLEnv, command_name: str, threshold: float, body_names: list[str] | None = None
) -> torch.Tensor:
    """Any of the selected tracked bodies is more than ``threshold`` above or below its reference height."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    ids = command.body_ids(body_names)
    error = torch.abs(command.body_pos_relative_w[:, ids, 2] - command.robot_body_pos_w[:, ids, 2])
    return torch.any(error > threshold, dim=-1)
