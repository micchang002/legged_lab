# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Map envs to the sub-terrain type of their terrain column, and rebuild the terrain height map.

WMP selects terrain-specific rewards, spawn rules and commands by slicing the env index (``gap_start_idx`` ...).
In Isaac Lab the same information is the env's terrain column (:attr:`TerrainImporter.terrain_types`), which a
curriculum-based generator fills with sub-terrains in proportion order.
"""

from __future__ import annotations

import numpy as np
import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def terrain_column_mask(env: ManagerBasedEnv, terrain_names: Sequence[str]) -> torch.Tensor:
    """Boolean mask over terrain columns that hold one of ``terrain_names``.

    Uses the same column -> sub-terrain assignment as ``TerrainGenerator._generate_curriculum_terrains``.
    The result is cached on the terrain importer.
    """
    cache = env.scene.terrain.__dict__.setdefault("_column_mask_cache", {})
    key = tuple(terrain_names)
    if key in cache:
        return cache[key]
    gen_cfg = env.scene.terrain.cfg.terrain_generator
    if gen_cfg is None or not gen_cfg.curriculum:
        raise ValueError("Terrain-type masks need a curriculum-based terrain generator.")
    names = list(gen_cfg.sub_terrains.keys())
    unknown = set(terrain_names) - set(names)
    if unknown:
        raise ValueError(f"Unknown sub-terrains {unknown}. Available: {names}.")
    proportions = np.array([sub_cfg.proportion for sub_cfg in gen_cfg.sub_terrains.values()])
    cum_proportions = np.cumsum(proportions / np.sum(proportions))
    mask = [
        names[np.min(np.where(col / gen_cfg.num_cols + 0.001 < cum_proportions)[0])] in terrain_names
        for col in range(gen_cfg.num_cols)
    ]
    cache[key] = torch.tensor(mask, dtype=torch.bool, device=env.device)
    return cache[key]


def terrain_height_map(
    env: ManagerBasedEnv, resolution: float | None = None
) -> tuple[torch.Tensor, tuple[float, float], float]:
    """Terrain height at the centres of a grid over the generated tiles, with cells of ``resolution`` metres
    (default: the generator's ``horizontal_scale``).

    Isaac Lab does not keep the height field, so it is rebuilt once by ray casting the terrain mesh straight down; the
    grid can therefore be finer than the height field the terrain was made from. Missed rays (holes) read -100 m.
    Needs the terrain warp mesh of a ray-caster sensor (e.g. the height scanner). The result is cached on the terrain
    importer, per resolution.

    Returns:
        The ``(nx, ny)`` height grid, the world ``(x, y)`` of the grid corner, and the cell size.
    """
    terrain = env.scene.terrain
    gen = terrain.cfg.terrain_generator
    hs = gen.horizontal_scale if resolution is None else resolution
    cache = terrain.__dict__.setdefault("_height_map_cache", {})
    if hs in cache:
        return cache[hs]
    from isaaclab.sensors import RayCaster
    from isaaclab.utils.warp import raycast_mesh

    mesh = RayCaster.meshes.get(terrain.cfg.prim_path)
    if mesh is None:
        raise RuntimeError(
            f"The terrain height map needs the terrain warp mesh of a ray-caster sensor on '{terrain.cfg.prim_path}'"
            " (e.g. the height scanner)."
        )
    origin = (-0.5 * gen.size[0] * gen.num_rows, -0.5 * gen.size[1] * gen.num_cols)
    nx, ny = round(gen.size[0] * gen.num_rows / hs), round(gen.size[1] * gen.num_cols / hs)
    xs = origin[0] + (torch.arange(nx, device=env.device) + 0.5) * hs
    ys = origin[1] + (torch.arange(ny, device=env.device) + 0.5) * hs
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    starts = torch.stack((gx, gy, torch.full_like(gx, 50.0)), dim=-1).view(-1, 3)
    dirs = torch.zeros_like(starts)
    dirs[:, 2] = -1.0
    heights = raycast_mesh(starts, dirs, mesh)[0][:, 2].view(nx, ny).to(env.device)
    heights = torch.nan_to_num(heights, posinf=-100.0, neginf=-100.0)
    cache[hs] = (heights, origin, hs)
    return cache[hs]

