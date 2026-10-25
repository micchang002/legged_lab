# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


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

    from legged_lab_tasks.mdp.terrain_masks import terrain_column_mask

    remaining = torch.ones(len(env_ids), dtype=torch.bool, device=env_ids.device)
    terrain_types = env.scene.terrain.terrain_types[env_ids]
    for name, ranges in (terrain_pose_ranges or {}).items():
        mask = terrain_column_mask(env, (name,))[terrain_types] & remaining
        if mask.any():
            reset_root_state_uniform(env, env_ids[mask], {**pose_range, **ranges}, velocity_range, asset_cfg)
        remaining &= ~mask
    if remaining.any():
        reset_root_state_uniform(env, env_ids[remaining], pose_range, velocity_range, asset_cfg)
