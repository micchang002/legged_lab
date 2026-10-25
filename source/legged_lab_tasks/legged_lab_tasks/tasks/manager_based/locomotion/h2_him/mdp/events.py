# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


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


def reset_root_state_per_terrain(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]],
    terrain_pose_ranges: dict[str, dict[str, tuple[float, float]]] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """:func:`~isaaclab.envs.mdp.reset_root_state_uniform` with a per-terrain-type pose range.

    Envs whose terrain column holds a sub-terrain named in ``terrain_pose_ranges`` use that entry's ranges (missing
    keys fall back to ``pose_range``); all other envs use ``pose_range``. Needs a curriculum-based terrain generator.
    """
    from isaaclab.envs.mdp import reset_root_state_uniform

    from ...go2_him.mdp.terrain_masks import terrain_column_mask

    remaining = torch.ones(len(env_ids), dtype=torch.bool, device=env_ids.device)
    terrain_types = env.scene.terrain.terrain_types[env_ids]
    for name, ranges in (terrain_pose_ranges or {}).items():
        mask = terrain_column_mask(env, (name,))[terrain_types] & remaining
        if mask.any():
            reset_root_state_uniform(env, env_ids[mask], {**pose_range, **ranges}, velocity_range, asset_cfg)
        remaining &= ~mask
    if remaining.any():
        reset_root_state_uniform(env, env_ids[remaining], pose_range, velocity_range, asset_cfg)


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
