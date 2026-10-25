# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Observations of the H2 tracking task.

:func:`proprio_one_step_obs` is the H2 HIM one-step observation without the velocity command (the HIM estimator's
history entry)::

    [ base_ang_vel(3), projected_gravity(3), joint_pos_rel(J), joint_vel_rel(J), last_action(J) ]

The reference is given to the actor as a separate group (:func:`motion_command`, :func:`motion_anchor_ori_b`), fed to
the policy MLP directly. The ``*_b`` anchor / body terms are privileged critic inputs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

from isaaclab_tasks.manager_based.locomotion.velocity import mdp

from ...h2_him.mdp import observations as him_obs

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .commands import MotionCommand


def proprio_one_step_obs(
    env: ManagerBasedRLEnv,
    add_noise: bool = False,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    joint_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """One-step proprioception (``6 + 3 * J``), with the H2 HIM per-component uniform noise if ``add_noise``."""
    joint_pos = mdp.joint_pos_rel(env, asset_cfg=joint_asset_cfg)
    last_action = mdp.last_action(env)
    obs = torch.cat(
        (
            mdp.base_ang_vel(env, asset_cfg=asset_cfg),
            mdp.projected_gravity(env, asset_cfg=asset_cfg),
            joint_pos,
            mdp.joint_vel_rel(env, asset_cfg=joint_asset_cfg),
            last_action,
        ),
        dim=-1,
    )
    if add_noise:
        num_joints, num_actions = joint_pos.shape[-1], last_action.shape[-1]
        scales = torch.tensor(
            [him_obs._NOISE_ANG_VEL] * 3
            + [him_obs._NOISE_GRAVITY] * 3
            + [him_obs._NOISE_JOINT_POS] * num_joints
            + [him_obs._NOISE_JOINT_VEL] * num_joints
            + [him_obs._NOISE_LAST_ACTION] * num_actions,
            device=obs.device,
        )
        obs = obs + (2.0 * torch.rand_like(obs) - 1.0) * scales
    return obs


def motion_command(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Reference joint positions and velocities of the actioned joints."""
    return env.command_manager.get_command(command_name)


def _anchor_b(env: ManagerBasedRLEnv, command_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return math_utils.subtract_frame_transforms(
        command.robot_anchor_pos_w, command.robot_anchor_quat_w, command.anchor_pos_w, command.anchor_quat_w
    )


def motion_anchor_ori_b(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Reference anchor orientation in the robot anchor frame: the first two rotation-matrix columns (6)."""
    _, quat = _anchor_b(env, command_name)
    return math_utils.matrix_from_quat(quat)[..., :2].reshape(quat.shape[0], -1)


def motion_anchor_pos_b(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Reference anchor position in the robot anchor frame (privileged: needs the global position)."""
    pos, _ = _anchor_b(env, command_name)
    return pos


def _robot_bodies_b(env: ManagerBasedRLEnv, command_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    command: MotionCommand = env.command_manager.get_term(command_name)
    num_bodies = len(command.body_names)
    return math_utils.subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None].expand(-1, num_bodies, -1),
        command.robot_anchor_quat_w[:, None].expand(-1, num_bodies, -1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )


def robot_body_pos_b(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Tracked robot bodies' positions in the robot anchor frame."""
    pos, _ = _robot_bodies_b(env, command_name)
    return pos.reshape(pos.shape[0], -1)


def robot_body_ori_b(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Tracked robot bodies' orientations in the robot anchor frame (6 per body)."""
    _, quat = _robot_bodies_b(env, command_name)
    return math_utils.matrix_from_quat(quat)[..., :2].reshape(quat.shape[0], -1)
