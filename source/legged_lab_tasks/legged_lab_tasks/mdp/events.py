# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Event functions shared by the locomotion tasks."""

from __future__ import annotations

import math
import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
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


def lock_joints(
    env: ManagerBasedEnv, env_ids: torch.Tensor | None, asset_cfg: SceneEntityCfg, position: float = 0.0
):
    """Lock joints at ``position`` by setting both of their position limits to it.

    The default joint positions are clamped into the new limits by the articulation, and the PD targets of the locked
    joints are set to ``position`` so the actuators do not push against the limits.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    num_joints = asset.num_joints if joint_ids == slice(None) else len(joint_ids)
    limits = torch.full((asset.num_instances, num_joints, 2), position, device=asset.device)
    asset.write_joint_position_limit_to_sim(limits, joint_ids=joint_ids, warn_limit_violation=False)
    target = asset.data.joint_pos_target.clone()
    target[:, joint_ids] = position
    asset.set_joint_position_target(target)


def randomize_pd_gains_and_motor_strength(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    gain_scale_range: tuple[float, float] = (0.9, 1.1),
    strength_range: tuple[float, float] = (0.8, 1.2),
):
    """Scale each joint's PD gains and motor strength around their nominal (default) values.

    Per env and joint, ``kp_scale``, ``kd_scale`` ~ U(``gain_scale_range``) and ``strength`` ~ U(``strength_range``).
    For implicit (PhysX PD) actuators, a motor strength ``s`` multiplying the PD torque (legged_gym ``motor_strength``)
    equals scaling both gains by ``s``, so ``Kp = Kp0 * kp_scale * s`` and ``Kd = Kd0 * kd_scale * s``. The torque limit
    is unchanged. Resampled from the nominal gains on every call, so the scales do not compound.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)
    joint_ids = asset_cfg.joint_ids
    if isinstance(joint_ids, slice):
        joint_ids = torch.arange(asset.num_joints, device=asset.device)
    else:
        joint_ids = torch.as_tensor(joint_ids, device=asset.device)
    shape = (len(env_ids), len(joint_ids))
    kp_scale = math_utils.sample_uniform(*gain_scale_range, shape, asset.device)
    kd_scale = math_utils.sample_uniform(*gain_scale_range, shape, asset.device)
    strength = math_utils.sample_uniform(*strength_range, shape, asset.device)
    rows, cols = env_ids[:, None], joint_ids[None, :]
    stiffness = asset.data.default_joint_stiffness[rows, cols] * kp_scale * strength
    damping = asset.data.default_joint_damping[rows, cols] * kd_scale * strength
    asset.write_joint_stiffness_to_sim(stiffness, joint_ids=joint_ids, env_ids=env_ids)
    asset.write_joint_damping_to_sim(damping, joint_ids=joint_ids, env_ids=env_ids)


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
