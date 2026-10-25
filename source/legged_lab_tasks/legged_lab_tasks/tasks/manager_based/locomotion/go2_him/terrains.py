# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Parkour-style terrains for the Go2 HIM task (RENet, Zhang et al. 2025).

RENet trains on gaps, high platforms, stairs and discrete obstacles under a 10-level progressive curriculum.

The gap and high-platform sub-terrains are *tracks* along the tile's +x axis (the layout of extreme-parkour-style
terrains): the robot spawns on a start platform near the -x edge of the tile, facing +x, and meets several obstacles in
a row while walking forward:

- ``gap``: platforms separated by several gaps (holes) to jump over.
- ``platform``: several high platforms on flat ground to climb onto and jump down from.

Each track ends at ground level on the +x edge, which continues seamlessly into the start platform of the next (harder)
tile of the same column.
"""

from __future__ import annotations

import numpy as np
import trimesh
from dataclasses import MISSING

import isaaclab.terrains as terrain_gen
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass

_TERRAIN_THICKNESS = 1.0
"""Thickness of the terrain slabs below the walking surface (m)."""


def _slab(x0: float, x1: float, width: float, top: float) -> trimesh.Trimesh:
    """Box spanning ``[x0, x1]`` along x and the full tile width along y, with its top surface at ``top``."""
    height = _TERRAIN_THICKNESS + top
    dims = (x1 - x0, width, height)
    center = (0.5 * (x0 + x1), 0.5 * width, top - 0.5 * height)
    return trimesh.creation.box(dims, trimesh.transformations.translation_matrix(center))


def gap_track_terrain(difficulty: float, cfg: GapTrackTerrainCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Track of platforms separated by multiple gaps along +x.

    The gap width grows linearly with the difficulty within :attr:`GapTrackTerrainCfg.gap_width_range`. The platforms
    between gaps have random lengths in :attr:`GapTrackTerrainCfg.platform_length_range`. Gaps are holes (no floor).
    """
    length, width = cfg.size
    gap_width = cfg.gap_width_range[0] + difficulty * (cfg.gap_width_range[1] - cfg.gap_width_range[0])

    meshes = []
    x_start, x_end = 0.0, cfg.start_length
    while True:
        next_length = np.random.uniform(*cfg.platform_length_range)
        if x_end + gap_width + next_length > length:
            break
        meshes.append(_slab(x_start, x_end, width, 0.0))
        x_start = x_end + gap_width
        x_end = x_start + next_length
    # the last platform extends to the end of the tile
    meshes.append(_slab(x_start, length, width, 0.0))

    origin = np.array([0.5 * cfg.start_length, 0.5 * width, 0.0])
    return meshes, origin


def platform_track_terrain(
    difficulty: float, cfg: PlatformTrackTerrainCfg
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Flat ground with :attr:`PlatformTrackTerrainCfg.num_platforms` high platforms along +x to climb on and jump down.

    The platform height grows linearly with the difficulty within :attr:`PlatformTrackTerrainCfg.platform_height_range`.
    Platform lengths and the flat ground before each platform are random in
    :attr:`PlatformTrackTerrainCfg.platform_length_range` and :attr:`PlatformTrackTerrainCfg.ground_length_range`. At
    least the minimum ground length is kept after the last platform to land on.

    Raises:
        ValueError: If the platforms do not fit in the tile for the configured lengths.
    """
    length, width = cfg.size
    height = cfg.platform_height_range[0] + difficulty * (
        cfg.platform_height_range[1] - cfg.platform_height_range[0]
    )

    max_length = (
        cfg.start_length
        + cfg.num_platforms * (cfg.ground_length_range[1] + cfg.platform_length_range[1])
        + cfg.ground_length_range[0]
    )
    if max_length > length + 1e-6:
        raise ValueError(
            f"PlatformTrackTerrainCfg: {cfg.num_platforms} platforms need up to {max_length:.2f} m, but the tile is"
            f" {length:.2f} m long. Reduce the ground/platform length ranges or the number of platforms."
        )

    meshes = [_slab(0.0, length, width, 0.0)]
    x = cfg.start_length
    for _ in range(cfg.num_platforms):
        x += np.random.uniform(*cfg.ground_length_range)
        platform_length = np.random.uniform(*cfg.platform_length_range)
        meshes.append(_slab(x, x + platform_length, width, height))
        x += platform_length

    origin = np.array([0.5 * cfg.start_length, 0.5 * width, 0.0])
    return meshes, origin


@configclass
class GapTrackTerrainCfg(SubTerrainBaseCfg):
    """Configuration for :func:`gap_track_terrain`."""

    function = gap_track_terrain

    gap_width_range: tuple[float, float] = MISSING
    """Gap width (m) at the minimum and maximum difficulty."""

    platform_length_range: tuple[float, float] = (1.0, 1.5)
    """Random length (m) of the platforms between gaps."""

    start_length: float = 2.0
    """Length (m) of the start platform at the -x edge of the tile. The robot spawns at its center."""


@configclass
class PlatformTrackTerrainCfg(SubTerrainBaseCfg):
    """Configuration for :func:`platform_track_terrain`."""

    function = platform_track_terrain

    platform_height_range: tuple[float, float] = MISSING
    """Platform height (m) at the minimum and maximum difficulty."""

    num_platforms: int = 3
    """Number of high platforms on the track."""

    platform_length_range: tuple[float, float] = (0.8, 1.0)
    """Random length (m) of each high platform."""

    ground_length_range: tuple[float, float] = (0.6, 0.8)
    """Random length (m) of the flat ground before each platform (and the minimum after the last one)."""

    start_length: float = 2.0
    """Length (m) of the flat start area at the -x edge of the tile. The robot spawns at its center."""


RENET_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=True,
    sub_terrains={
        "gap": GapTrackTerrainCfg(proportion=0.25, gap_width_range=(0.1, 0.8)),
        "platform": PlatformTrackTerrainCfg(proportion=0.25, platform_height_range=(0.05, 0.55)),
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.05, 0.2),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.1,
            step_height_range=(0.05, 0.2),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
        ),
        "discrete_obstacles": terrain_gen.HfDiscreteObstaclesTerrainCfg(
            proportion=0.15,
            obstacle_height_mode="choice",
            obstacle_width_range=(0.25, 0.75),
            obstacle_height_range=(0.05, 0.2),
            num_obstacles=40,
            platform_width=2.0,
            border_width=0.25,
        ),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.1, noise_range=(0.01, 0.06), noise_step=0.01, border_width=0.25
        ),
    },
)
"""Gap / high-platform tracks, stairs, discrete obstacles and rough ground with a 10-level curriculum."""
