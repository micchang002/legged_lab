# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Termination functions shared by the locomotion tasks (WMP ``a1_amp`` failure rules)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def root_height_below_env_origin(
    env: ManagerBasedRLEnv, depth: float = 1.0, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Terminate when the root falls more than ``depth`` below its (terrain) environment origin, e.g. into a gap."""
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.root_pos_w[:, 2] < env.scene.env_origins[:, 2] - depth


def wmp_amp_fall(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """WMP ``a1_amp`` fall: world z velocity below -3 m/s (dropping into a gap) or base upside down."""
    asset: Articulation = env.scene[asset_cfg.name]
    return (asset.data.root_lin_vel_w[:, 2] < -3.0) | (asset.data.projected_gravity_b[:, 2] > 0.0)


def wmp_amp_vel_violate(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    max_error: float = 1.5,
    min_level: int = 3,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """WMP ``a1_amp`` ``vel_violate``: base-frame forward speed more than ``max_error`` behind the command.

    For a forward command the robot is terminated when ``v_x - c_x < -max_error``, for a backward command when
    ``v_x - c_x > max_error``. Only active above terrain level ``min_level``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)[:, 0]
    error = asset.data.root_lin_vel_b[:, 0] - command
    violate = ((error > max_error) & (command < 0.0)) | ((error < -max_error) & (command > 0.0))
    return violate & (env.scene.terrain.terrain_levels > min_level)
