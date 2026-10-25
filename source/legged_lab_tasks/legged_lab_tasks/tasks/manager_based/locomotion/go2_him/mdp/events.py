# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Event functions for the Go2 HIM environment."""

from __future__ import annotations

import math
import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCamera

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def randomize_camera_mount(
    env: ManagerBasedEnv,
    env_ids: Sequence[int] | None,
    sensor_cfg: SceneEntityCfg,
    nominal_pos: tuple[float, float, float],
    nominal_pitch_deg: float,
    pos_range: float = 0.01,
    angle_range_deg: float = 5.0,
):
    """Randomize the mounting pose of a ray-caster camera to mimic real mounting inaccuracies (RENet Sec. III-C).

    The camera offset (relative to its parent body, "world" convention: forward ``+X``, up ``+Z``) is set to the nominal
    position plus ``U(-pos_range, pos_range)`` per axis, and to the nominal pitch (positive = looking down) plus
    ``U(-angle_range_deg, angle_range_deg)`` pitch and yaw deviations.
    """
    sensor: RayCasterCamera = env.scene.sensors[sensor_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=env.device)
    num = len(env_ids)

    pos = torch.tensor(nominal_pos, device=env.device).repeat(num, 1)
    pos += math_utils.sample_uniform(-pos_range, pos_range, (num, 3), device=env.device)

    max_angle = math.radians(angle_range_deg)
    pitch = math.radians(nominal_pitch_deg) + math_utils.sample_uniform(-max_angle, max_angle, (num,), env.device)
    yaw = math_utils.sample_uniform(-max_angle, max_angle, (num,), env.device)
    quat = math_utils.quat_from_euler_xyz(torch.zeros_like(pitch), pitch, yaw)

    # The ray-caster camera stores its offset relative to the parent body in the "world" convention.
    sensor._offset_pos[env_ids] = pos
    sensor._offset_quat[env_ids] = quat


def reset_root_state_wmp(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]],
    centerline_terrain_names: tuple[str, ...] = ("gap", "tilt"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """:func:`~isaaclab.envs.mdp.reset_root_state_uniform`, but with no y offset on ``centerline_terrain_names``.

    WMP spawns robots within 1 m of the tile origin in x and y, except on gap and tilt tiles, whose walkable strip or
    gate opening is centred on the tile, where only the x offset is sampled.
    """
    from isaaclab.envs.mdp import reset_root_state_uniform

    from .terrain_masks import terrain_column_mask

    centerline = terrain_column_mask(env, centerline_terrain_names)[env.scene.terrain.terrain_types[env_ids]]
    free_ids, center_ids = env_ids[~centerline], env_ids[centerline]
    if len(free_ids):
        reset_root_state_uniform(env, free_ids, pose_range, velocity_range, asset_cfg)
    if len(center_ids):
        reset_root_state_uniform(env, center_ids, {**pose_range, "y": (0.0, 0.0)}, velocity_range, asset_cfg)
