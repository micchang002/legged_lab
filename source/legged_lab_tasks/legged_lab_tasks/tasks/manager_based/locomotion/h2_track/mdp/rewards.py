# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Motion-tracking rewards (BeyondMimic's exponential tracking kernels plus joint and foot-contact matching).

Every tracking term is ``exp(-error / std**2)`` in ``(0, 1]``. ``body_names`` selects tracked bodies of the motion
command (all of them by default).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .commands import MotionCommand


def _command(env: ManagerBasedRLEnv, command_name: str) -> MotionCommand:
    return env.command_manager.get_term(command_name)


def motion_global_anchor_position_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    command = _command(env, command_name)
    error = torch.sum(torch.square(command.anchor_pos_w - command.robot_anchor_pos_w), dim=-1)
    return torch.exp(-error / std**2)


def motion_global_anchor_orientation_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    command = _command(env, command_name)
    error = math_utils.quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w) ** 2
    return torch.exp(-error / std**2)


def motion_relative_body_position_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command = _command(env, command_name)
    ids = command.body_ids(body_names)
    error = torch.sum(torch.square(command.body_pos_relative_w[:, ids] - command.robot_body_pos_w[:, ids]), dim=-1)
    return torch.exp(-error.mean(-1) / std**2)


def motion_relative_body_orientation_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command = _command(env, command_name)
    ids = command.body_ids(body_names)
    error = math_utils.quat_error_magnitude(command.body_quat_relative_w[:, ids], command.robot_body_quat_w[:, ids]) ** 2
    return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_linear_velocity_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command = _command(env, command_name)
    ids = command.body_ids(body_names)
    error = torch.sum(torch.square(command.body_lin_vel_w[:, ids] - command.robot_body_lin_vel_w[:, ids]), dim=-1)
    return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_angular_velocity_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command = _command(env, command_name)
    ids = command.body_ids(body_names)
    error = torch.sum(torch.square(command.body_ang_vel_w[:, ids] - command.robot_body_ang_vel_w[:, ids]), dim=-1)
    return torch.exp(-error.mean(-1) / std**2)


def motion_joint_position_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """Mean squared error of the actioned joint positions."""
    command = _command(env, command_name)
    ids = command.joint_ids
    error = torch.mean(torch.square(command.joint_pos[:, ids] - command.robot_joint_pos[:, ids]), dim=-1)
    return torch.exp(-error / std**2)


def motion_feet_contact_match(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    foot_body_names: list[str],
    force_threshold: float = 1.0,
) -> torch.Tensor:
    """Fraction of feet whose contact state matches the reference contact labels of the motion file.

    ``sensor_cfg.body_names`` must resolve to the feet in ``foot_body_names`` order.
    """
    command = _command(env, command_name)
    motion = command.motion
    ids = [motion.foot_names.index(name) for name in foot_body_names]
    ref_contact = motion.foot_contact[command.time_steps][:, ids]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids]
    contact = forces.norm(dim=-1).amax(dim=1) > force_threshold
    return (contact == ref_contact).float().mean(-1)
