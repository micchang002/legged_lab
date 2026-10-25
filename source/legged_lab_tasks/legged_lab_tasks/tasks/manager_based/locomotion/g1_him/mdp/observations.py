# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation functions for the Unitree G1 Hybrid Internal Model (HIM) environment.

Like the Go1 HIM environment, HIM consumes a *stacked history* of a single fixed-layout "one-step" observation
produced by a single observation term (:func:`one_step_obs`) so that the group-level ``history_length`` yields
per-timestep history blocks (``[o_{t-H+1}, ..., o_t]``), most recent last.

The G1 (this config) has 37 actuated DOF, all of which the policy controls, so the one-step observation is
``3 + 3 + 3 + 37 + 37 + 37 = 120``-dimensional::

    [ base_ang_vel(3), projected_gravity(3), velocity_commands(3),
      joint_pos_rel(37), joint_vel_rel(37), last_action(37) ]

The (privileged) base *linear* velocity is intentionally excluded from the one-step observation: the HIM estimator
reconstructs it from the observation history. The critic observation prepends the true base linear velocity so the
estimator can be supervised (see ``rough_env_cfg.py``).
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg

from isaaclab_tasks.manager_based.locomotion.velocity import mdp

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# Per-component additive-uniform noise scales (per scalar). The joint blocks and the last-action block are expanded to
# the observed-joint / action count at runtime, so this stays correct regardless of those sizes.
_NOISE_ANG_VEL = 0.2
_NOISE_GRAVITY = 0.05
_NOISE_COMMANDS = 0.0
_NOISE_JOINT_POS = 0.01
_NOISE_JOINT_VEL = 1.5
_NOISE_LAST_ACTION = 0.0

# Cache the assembled noise-scale vector per (device, num_joints, num_actions).
_NOISE_VEC_CACHE: dict[tuple[torch.device, int, int], torch.Tensor] = {}


def _noise_vec(device: torch.device, num_joints: int, num_actions: int) -> torch.Tensor:
    """Return (and cache) the per-component noise-scale vector for a device, observed-joint count and action count."""
    key = (device, num_joints, num_actions)
    vec = _NOISE_VEC_CACHE.get(key)
    if vec is None:
        scales = (
            [_NOISE_ANG_VEL] * 3
            + [_NOISE_GRAVITY] * 3
            + [_NOISE_COMMANDS] * 3
            + [_NOISE_JOINT_POS] * num_joints
            + [_NOISE_JOINT_VEL] * num_joints
            + [_NOISE_LAST_ACTION] * num_actions
        )
        vec = torch.tensor(scales, device=device)
        _NOISE_VEC_CACHE[key] = vec
    return vec


def one_step_obs(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    add_noise: bool = False,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    joint_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Compute the one-step locomotion observation (``3 + 3 + 3 + 2 * num_obs_joints + num_actions``-d).

    Args:
        env: The environment instance.
        command_name: Name of the velocity command term.
        add_noise: If True, add per-component additive-uniform noise (used for the policy view; disabled for the
            clean critic view and for play).
        asset_cfg: The robot asset configuration (used for the base ang-vel / projected-gravity terms).
        joint_asset_cfg: Robot asset config selecting which joints appear in the joint_pos / joint_vel blocks. Defaults
            to all joints (the G1 HIM env controls every joint, so observations and actions stay 1:1).

    Returns:
        Tensor of shape ``(num_envs, 3 + 3 + 3 + 2 * num_obs_joints + num_actions)``.
    """
    ang_vel = mdp.base_ang_vel(env, asset_cfg=asset_cfg)
    gravity = mdp.projected_gravity(env, asset_cfg=asset_cfg)
    commands = mdp.generated_commands(env, command_name=command_name)
    joint_pos = mdp.joint_pos_rel(env, asset_cfg=joint_asset_cfg)
    joint_vel = mdp.joint_vel_rel(env, asset_cfg=joint_asset_cfg)
    last_action = mdp.last_action(env)

    obs = torch.cat([ang_vel, gravity, commands, joint_pos, joint_vel, last_action], dim=-1)

    if add_noise:
        noise = (2.0 * torch.rand_like(obs) - 1.0) * _noise_vec(obs.device, joint_pos.shape[-1], last_action.shape[-1])
        obs = obs + noise

    return obs
