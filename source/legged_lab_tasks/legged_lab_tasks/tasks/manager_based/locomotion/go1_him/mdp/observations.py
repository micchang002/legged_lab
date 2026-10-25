# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation functions for the Go1 Hybrid Internal Model (HIM) environment.

HIM consumes a *stacked history* of a single fixed-layout "one-step" observation. To obtain per-timestep history blocks
(``[o_{t-H+1}, ..., o_t]``) rather than per-term history, the whole one-step observation is produced by a single
observation term (:func:`one_step_obs`) that is then given a group-level ``history_length``. The most recent one-step
observation is therefore the last ``45`` entries of the flattened history.

The 45-d one-step observation layout is::

    [ base_ang_vel(3), projected_gravity(3), velocity_commands(3),
      joint_pos_rel(12), joint_vel_rel(12), last_action(12) ]

Note that the (privileged) base *linear* velocity is intentionally excluded from the one-step observation: the HIM
estimator reconstructs it from the observation history. The critic observation prepends the true base linear velocity
so the estimator can be supervised (see ``rough_env_cfg.py``).
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg

from isaaclab_tasks.manager_based.locomotion.velocity import mdp

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# Per-component additive-uniform noise scales for the 45-d one-step observation.
_NOISE_SCALES = [0.2] * 3 + [0.05] * 3 + [0.0] * 3 + [0.01] * 12 + [1.5] * 12 + [0.0] * 12
_NOISE_VEC_CACHE: dict[torch.device, torch.Tensor] = {}


def _noise_vec(device: torch.device) -> torch.Tensor:
    """Return (and cache) the per-component noise-scale vector for a device."""
    vec = _NOISE_VEC_CACHE.get(device)
    if vec is None:
        vec = torch.tensor(_NOISE_SCALES, device=device)
        _NOISE_VEC_CACHE[device] = vec
    return vec


def one_step_obs(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    add_noise: bool = False,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Compute the 45-d one-step locomotion observation.

    Args:
        env: The environment instance.
        command_name: Name of the velocity command term.
        add_noise: If True, add per-component additive-uniform noise (used for the policy view; disabled for the
            clean critic view and for play).
        asset_cfg: The robot asset configuration.

    Returns:
        Tensor of shape ``(num_envs, 45)``.
    """
    ang_vel = mdp.base_ang_vel(env, asset_cfg=asset_cfg)
    gravity = mdp.projected_gravity(env, asset_cfg=asset_cfg)
    commands = mdp.generated_commands(env, command_name=command_name)
    joint_pos = mdp.joint_pos_rel(env, asset_cfg=asset_cfg)
    joint_vel = mdp.joint_vel_rel(env, asset_cfg=asset_cfg)
    last_action = mdp.last_action(env)

    obs = torch.cat([ang_vel, gravity, commands, joint_pos, joint_vel, last_action], dim=-1)

    if add_noise:
        noise = (2.0 * torch.rand_like(obs) - 1.0) * _noise_vec(obs.device)
        obs = obs + noise

    return obs
