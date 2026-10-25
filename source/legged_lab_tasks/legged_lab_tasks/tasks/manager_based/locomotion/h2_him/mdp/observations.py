# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation functions for the Unitree H2 Hybrid Internal Model (HIM) environment.

Like the Go1 HIM environment, HIM consumes a *stacked history* of a single fixed-layout "one-step" observation
produced by a single observation term (:func:`one_step_obs`) so that the group-level ``history_length`` yields
per-timestep history blocks (``[o_{t-H+1}, ..., o_t]``), most recent last.

The H2 has 31 DOF, but the policy controls only 18 of them (the legs plus shoulder-pitch, shoulder-roll and elbow). The one-step
observation covers those 18 actioned joints (proprioception is restricted to the controlled joints, so obs and actions
stay 1:1), and optionally a front height-scan (``height_sensor_cfg``) appended at the end::

    [ base_ang_vel(3), projected_gravity(3), velocity_commands(3),
      joint_pos_rel(18), joint_vel_rel(18), last_action(18), optional_height_scan(M)? ]

``height_sensor_cfg`` is optional and kept for flexibility, but the H2 HIM env leaves it unset: the one-step
observation is proprioception-only (``3 + 3 + 3 + 18 + 18 + 18 = 63``-dimensional) and is stacked into the HIM history
(the estimator's input/target). The actor receives depth images as a separate observation group; height scans are
reserved for the privileged critic observation. The policy
and critic ``one_step_obs`` must still share the same (proprio-only) layout so the estimator's target lines up.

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
_NOISE_HEIGHT = 0.1

# Cache the assembled noise-scale vector per (device, num_joints, num_actions, num_height).
_NOISE_VEC_CACHE: dict[tuple[torch.device, int, int, int], torch.Tensor] = {}


def _noise_vec(device: torch.device, num_joints: int, num_actions: int, num_height: int) -> torch.Tensor:
    """Return (and cache) the per-component noise-scale vector for the given joint / action / height-scan sizes."""
    key = (device, num_joints, num_actions, num_height)
    vec = _NOISE_VEC_CACHE.get(key)
    if vec is None:
        scales = (
            [_NOISE_ANG_VEL] * 3
            + [_NOISE_GRAVITY] * 3
            + [_NOISE_COMMANDS] * 3
            + [_NOISE_JOINT_POS] * num_joints
            + [_NOISE_JOINT_VEL] * num_joints
            + [_NOISE_LAST_ACTION] * num_actions
            + [_NOISE_HEIGHT] * num_height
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
    height_sensor_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Compute the one-step locomotion observation (``9 + 2 * num_obs_joints + num_actions + num_height``-d).

    Args:
        env: The environment instance.
        command_name: Name of the velocity command term.
        add_noise: If True, add per-component additive-uniform noise (used for the policy view; disabled for the
            clean critic view and for play).
        asset_cfg: The robot asset configuration (used for the base ang-vel / projected-gravity terms).
        joint_asset_cfg: Robot asset config selecting which joints appear in the joint_pos / joint_vel blocks. Defaults
            to all joints; the H2 HIM env restricts it to the actioned joints so observations and actions stay 1:1.
        height_sensor_cfg: If given, a height-scan sensor whose (terrain-relative, clipped to [-1, 1]) scan is appended
            to the end of the observation. Pass the same sensor to the policy and critic one-step terms so the HIM
            estimator's target layout matches the actor input.

    Returns:
        Tensor of shape ``(num_envs, 9 + 2 * num_obs_joints + num_actions + num_height)``.
    """
    ang_vel = mdp.base_ang_vel(env, asset_cfg=asset_cfg)
    gravity = mdp.projected_gravity(env, asset_cfg=asset_cfg)
    commands = mdp.generated_commands(env, command_name=command_name)
    joint_pos = mdp.joint_pos_rel(env, asset_cfg=joint_asset_cfg)
    joint_vel = mdp.joint_vel_rel(env, asset_cfg=joint_asset_cfg)
    last_action = mdp.last_action(env)

    parts = [ang_vel, gravity, commands, joint_pos, joint_vel, last_action]
    num_height = 0
    if height_sensor_cfg is not None:
        height = mdp.height_scan(env, sensor_cfg=height_sensor_cfg).clip(-1.0, 1.0)
        parts.append(height)
        num_height = height.shape[-1]

    obs = torch.cat(parts, dim=-1)

    if add_noise:
        noise = (2.0 * torch.rand_like(obs) - 1.0) * _noise_vec(
            obs.device, joint_pos.shape[-1], last_action.shape[-1], num_height
        )
        obs = obs + noise

    return obs
