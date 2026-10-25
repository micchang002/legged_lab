# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terrain curriculum ported from ``wmp_go1`` (``legged_gym/utils/terrain.py``, https://github.com/haozhang04/wmp_go1).

WMP builds a grid of 8 x 8 m tiles: one terrain type per column, the difficulty of row ``i`` is ``d = i / num_rows``
and some types use the normalized ``nd = i / (num_rows - 1)``. This module keeps 11 of its 17 types with their WMP
``a1_amp`` proportions (in units of 1/20 of the columns):

========================  ====  ===============================================================================
type                      cols  geometry (easy -> hard)
========================  ====  ===============================================================================
``rough_slope_up``          1   inverted pyramid slope 0 -> 0.45 (start in the pit) + 5 cm noise
``rough_slope_down``        1   pyramid slope 0 -> 0.45 + 5 cm noise
``stairs_up``               2   inverted pyramid stairs, step 0.05 -> 0.21 m, depth 0.30-0.34 m
``stairs_down``             2   pyramid stairs, same steps
``discrete``                1   20 random 1-2 m blocks, height +-0.05 -> +-0.24 m + 5 cm noise
``gap``                     2   1-2 m wide strip over a 5 m drop with two gaps 0.1 -> 0.9 m (``nd``) + 5 cm noise
``continuous_gap``          1   0.3-0.4 m platforms (0-0.15 m high) between 0.3 m deep pits 0.1 -> 0.5 m wide
``bream``                   1   beams over a 1 m pit, length 0.9 -> 0.54 m, spacing 0.1 -> 0.46 m
``stairs_cliff``            2   10 steps up/down in a 2.4 m channel with cliffs, step 0.05 -> 0.26 m (``nd``)
``stepping_one_bridge``     1   single file of square stones over a 1 m pit, 0.6 -> 0.29 m wide
``rough_flat``              1   5 cm noise
========================  ====  ===============================================================================

Notes on the port:

- WMP's ``rough_slope`` column pair is split by column into an inverted (first) and a regular (second) pyramid; it is
  expressed here as the two types ``rough_slope_up`` / ``rough_slope_down``. Stairs *up* use a negative step height.
- The kept types fill 15 columns, so :func:`wmp_go1_terrain_cfg` defaults to ``num_cols=15``: every type then gets
  exactly as many columns as in WMP.
- Isaac Lab adds a random offset in ``[0, 1)`` row to the difficulty; it is snapped back to WMP's ``row / num_rows``.
- Tiles are generated at WMP's 80 x 80 pixels and edge-padded by one pixel, so the mesh is exactly 8 m wide and has
  no zero-height ring (Isaac Lab's ``height_field_to_mesh`` would add one around cliff and pit tiles).
- The spawn origin follows WMP: the tile centre, shifted along -x for ``stairs_cliff`` / ``continuous_gap``
  (to 0.9 m from the tile start), at ``z = 0`` for the terrains WMP pins, otherwise the highest
  point in the central 2 x 2 m.
- Geometry uses WMP's Go1/A1 dimensions unchanged.
"""

from __future__ import annotations

import numpy as np
import random
import trimesh

from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.terrains.height_field import HfTerrainBaseCfg
from isaaclab.terrains.height_field.utils import convert_height_field_to_mesh
from isaaclab.utils import configclass

from legged_lab_tasks.terrains.wmp_a1_amp import pyramid_sloped, pyramid_stairs, random_uniform

TERRAIN_PROPORTIONS = {
    "rough_slope_up": 0.05,
    "rough_slope_down": 0.05,
    "stairs_up": 0.1,
    "stairs_down": 0.1,
    "discrete": 0.05,
    "gap": 0.1,
    "continuous_gap": 0.05,
    "bream": 0.05,
    "stairs_cliff": 0.1,
    "stepping_one_bridge": 0.05,
    "rough_flat": 0.05,
}
"""WMP ``a1_amp`` proportions of the kept types (normalized by the generator; they sum to 0.75 = 15 / 20 columns)."""

_CLIFF = -1000
"""Height-field value of WMP's cliffs and holes (-5 m at a 5 mm vertical scale)."""


##
# WMP terrain ports (operate in place on an int16 height field indexed [x, y], in vertical-scale units)
##


def _discrete_obstacles(hf: np.ndarray, cfg: HfTerrainBaseCfg, max_height: float, min_size: float, max_size: float,
                        num_rects: int, platform_size: float):
    """isaacgym ``discrete_obstacles_terrain``."""
    max_height = int(max_height / cfg.vertical_scale)
    min_size = int(min_size / cfg.horizontal_scale)
    max_size = int(max_size / cfg.horizontal_scale)
    platform_size = int(platform_size / cfg.horizontal_scale)
    length, width = hf.shape
    height_range = [-max_height, -max_height // 2, max_height // 2, max_height]
    size_range = range(min_size, max_size, 4)
    for _ in range(num_rects):
        size_x = np.random.choice(size_range)
        size_y = np.random.choice(size_range)
        x0 = np.random.choice(range(0, length - size_x, 4))
        y0 = np.random.choice(range(0, width - size_y, 4))
        hf[x0:x0 + size_x, y0:y0 + size_y] = np.random.choice(height_range)
    x1, x2 = (length - platform_size) // 2, (length + platform_size) // 2
    y1, y2 = (width - platform_size) // 2, (width + platform_size) // 2
    hf[x1:x2, y1:y2] = 0


def _gap(hf: np.ndarray, cfg: HfTerrainBaseCfg, gap_size: float):
    """WMP ``gap_terrain``: a 1-2 m wide strip along x with a 3 m centre platform and a gap on each side."""
    gap = int(gap_size / cfg.horizontal_scale)
    cx, cy = hf.shape[0] // 2, hf.shape[1] // 2
    x1 = int(cx - 1 / cfg.horizontal_scale)
    x2 = int(cx + 2 / cfg.horizontal_scale)
    half_width = (1 + 1.0 * np.random.random()) / 2
    y1 = int(cy - half_width / cfg.horizontal_scale)
    y2 = int(cy + half_width / cfg.horizontal_scale)
    hf[:, :] = _CLIFF
    hf[gap:x1 - gap, y1:y2] = 0
    hf[x1:x2, y1:y2] = 0
    hf[x2 + gap:, y1:y2] = 0


def _continuous_gap(hf: np.ndarray, cfg: HfTerrainBaseCfg, difficulty: float):
    """WMP ``continuous_gap_terrain``: flat start, then narrow raised platforms separated by 0.3 m deep pits."""
    scale = cfg.horizontal_scale
    length = hf.shape[0]
    gap = max(1, round((0.1 + 0.4 * np.clip(difficulty / 0.9, 0.0, 1.0)) / scale))
    first = max(1, round(1.8 / scale))
    min_platform, max_platform = (max(1, round(size / scale)) for size in (0.3, 0.4))
    remaining, widths = length - first - gap, []
    while remaining >= min_platform + gap:
        width = np.random.randint(min_platform, min(max_platform, remaining - gap) + 1)
        widths.append(width)
        remaining -= width + gap
    if not widths:
        raise ValueError("Continuous gap does not fit in terrain tile")

    pit = round(-0.3 / cfg.vertical_scale)
    hf.fill(0)
    x = first + remaining
    for width in widths:
        hf[x:x + gap, :] = pit
        x += gap
        hf[x:x + width, :] = round(np.random.uniform(0.0, 0.15) / cfg.vertical_scale)
        x += width
    hf[x:, :] = pit


def _bream(hf: np.ndarray, cfg: HfTerrainBaseCfg, stone_size: float, stone_distance: float, max_height: float,
           platform_size: float = 2.0, depth: float = 1.0):
    """WMP ``bream_terrain``: beams of random width (0.5-1 m) and height along x over a pit, 2 m centre platform."""
    bream_length = max(1, int(stone_size / cfg.horizontal_scale))
    stone_distance = max(1, int(stone_distance / cfg.horizontal_scale))
    platform_size = max(1, int(platform_size / cfg.horizontal_scale))
    max_height = max(1, int(round(max_height / cfg.vertical_scale)))
    height_step = max(1, max_height // 4)
    height_range = np.arange(0, max_height + 1, step=height_step, dtype=np.int16)
    length = hf.shape[0]

    hf[:, :] = int(-depth / cfg.vertical_scale)

    cx, cy = hf.shape[0] // 2, hf.shape[1] // 2
    x1, x2 = cx - platform_size // 2, cx + platform_size // 2
    y1, y2 = cy - platform_size // 2, cy + platform_size // 2

    min_bream_width = max(1, int(0.5 / cfg.horizontal_scale))
    max_bream_width = max(min_bream_width + 1, int(1.0 / cfg.horizontal_scale))

    start = x1 - 1
    while start >= 0:
        bream_width = random.randint(min_bream_width, max_bream_width)
        row_y = int(cy - bream_width / 2)
        stop = max(0, start - bream_length)
        hf[stop:start, row_y:row_y + bream_width] = np.random.choice(height_range)
        start -= bream_length + stone_distance

    start = x2 + 1
    while start < length:
        bream_width = random.randint(min_bream_width, max_bream_width)
        row_y = int(cy - bream_width / 2)
        stop = min(length, start + bream_length)
        hf[start:stop, row_y:row_y + bream_width] = np.random.choice(height_range)
        start += bream_length + stone_distance

    hf[x1:x2, y1:y2] = 0


def _channel(hf: np.ndarray, cfg: HfTerrainBaseCfg, channel_width: float, start_after_origin: float,
             origin_x_offset: float) -> tuple[int, int, int]:
    """Cliffs everywhere except a centred channel along x. Returns ``(x, y1, y2)``: the obstacle start and channel."""
    channel_width = max(1, int(round(channel_width / cfg.horizontal_scale)))
    start_after_origin = int(round(start_after_origin / cfg.horizontal_scale))
    origin_x_offset = int(round(origin_x_offset / cfg.horizontal_scale))
    cx, cy = hf.shape[0] // 2, hf.shape[1] // 2
    y1 = max(0, cy - channel_width // 2)
    y2 = min(hf.shape[1], cy + channel_width // 2)
    hf[:, :] = _CLIFF
    hf[:, y1:y2] = 0
    return min(hf.shape[0], cx + origin_x_offset + start_after_origin), y1, y2


def _stairs_cliff(hf: np.ndarray, cfg: HfTerrainBaseCfg, step_height: float, step_width: float, num_steps: int = 10,
                  platform_length: float = 0.2, channel_width: float = 2.4, start_after_origin: float = 0.9,
                  origin_x_offset: float = -3.1):
    """WMP ``stairs_cliff_terrain``: stairs up, a short top platform and stairs down inside a cliff-lined channel."""
    step_height = int(round(step_height / cfg.vertical_scale))
    step_width = max(1, int(round(step_width / cfg.horizontal_scale)))
    platform_length = max(1, int(round(platform_length / cfg.horizontal_scale)))
    x, y1, y2 = _channel(hf, cfg, channel_width, start_after_origin, origin_x_offset)
    length = hf.shape[0]
    num_steps = min(num_steps, max(1, (length - x - platform_length) // (2 * step_width)))

    for step_idx in range(num_steps):
        x_next = min(length, x + step_width)
        hf[x:x_next, y1:y2] = (step_idx + 1) * step_height
        x = x_next
    x_next = min(length, x + platform_length)
    hf[x:x_next, y1:y2] = num_steps * step_height
    x = x_next
    for step_idx in range(num_steps):
        x_next = min(length, x + step_width)
        hf[x:x_next, y1:y2] = (num_steps - step_idx - 1) * step_height
        x = x_next


def _stepping_one_bridge(hf: np.ndarray, cfg: HfTerrainBaseCfg, stone_size: float, depth: float = 1.0,
                         platform_size: float = 2.0):
    """WMP ``stepping_one_bridge_terrain``: one file of square stones (0-4.5 cm high) along x over a pit."""
    stone_size = max(1, int(stone_size / cfg.horizontal_scale))
    platform_size = max(1, int(platform_size / cfg.horizontal_scale))
    length, width = hf.shape
    platform_y = (width - platform_size) // 2
    row_y = int(platform_y + platform_size / 2 - stone_size / 2)

    hf[:, :] = int(-depth / cfg.vertical_scale)
    height_range = np.arange(0, 10, step=2, dtype=np.int16)
    for start in range(0, length, stone_size):
        hf[start:min(length, start + stone_size), row_y:row_y + stone_size] = np.random.choice(height_range)

    x1, x2 = length // 2 - platform_size // 2, length // 2 + platform_size // 2
    hf[x1:x2, platform_y:platform_y + platform_size] = 0


##
# Sub-terrain
##


def wmp_go1_terrain(difficulty: float, cfg: WMPGo1TerrainCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """One WMP tile of type :attr:`WMPGo1TerrainCfg.kind` and its spawn origin."""
    row = min(cfg.num_levels - 1, int(difficulty * cfg.num_levels))
    d = row / cfg.num_levels
    nd = min(row / max(cfg.num_levels - 1, 1), 1.0)

    step_height = 0.05 + 0.18 * d
    hf = np.zeros((round(cfg.size[0] / cfg.horizontal_scale), round(cfg.size[1] / cfg.horizontal_scale)), np.int16)
    origin_x_offset, origin_z = 0.0, None
    noise = True

    if cfg.kind in ("rough_slope_up", "rough_slope_down"):
        slope = 0.5 * d
        pyramid_sloped(hf, cfg, slope=-slope if cfg.kind == "rough_slope_up" else slope, platform_size=3.0)
    elif cfg.kind in ("stairs_up", "stairs_down"):
        pyramid_stairs(hf, cfg, step_width=0.30 + random.random() * 0.04,
                       step_height=-step_height if cfg.kind == "stairs_up" else step_height, platform_size=3.0)
        noise = False
    elif cfg.kind == "discrete":
        _discrete_obstacles(hf, cfg, max_height=0.05 + 0.21 * d, min_size=1.0, max_size=2.0, num_rects=20,
                            platform_size=3.0)
    elif cfg.kind == "gap":
        _gap(hf, cfg, gap_size=0.10 + 0.80 * nd)
    elif cfg.kind == "continuous_gap":
        _continuous_gap(hf, cfg, d)
        origin_x_offset, origin_z, noise = 0.9 - cfg.size[0] / 2, 0.0, False
    elif cfg.kind == "bream":
        _bream(hf, cfg, stone_size=0.9 - 0.4 * d, stone_distance=0.1 + 0.4 * d, max_height=step_height)
        origin_z, noise = 0.0, False
    elif cfg.kind == "stairs_cliff":
        _stairs_cliff(hf, cfg, step_height=0.05 + 0.21 * nd, step_width=random.choice((0.2, 0.3, 0.4)))
        origin_x_offset, origin_z, noise = -3.1, 0.0, False
    elif cfg.kind == "stepping_one_bridge":
        _stepping_one_bridge(hf, cfg, stone_size=0.6 - 0.34 * d)
        origin_z, noise = 0.0, False
    elif cfg.kind != "rough_flat":
        raise ValueError(f"Unknown WMP terrain kind: {cfg.kind}")
    if noise:
        random_uniform(hf, cfg)

    # one-pixel edge padding: the mesh spans exactly cfg.size
    heights = np.pad(hf, ((0, 1), (0, 1)), mode="edge")
    vertices, triangles = convert_height_field_to_mesh(
        heights, cfg.horizontal_scale, cfg.vertical_scale, cfg.slope_threshold
    )
    mesh = trimesh.Trimesh(vertices=vertices, faces=triangles)

    if origin_z is None:
        x1 = int((cfg.size[0] / 2 - 1) / cfg.horizontal_scale)
        x2 = int((cfg.size[0] / 2 + 1) / cfg.horizontal_scale)
        y1 = int((cfg.size[1] / 2 - 1) / cfg.horizontal_scale)
        y2 = int((cfg.size[1] / 2 + 1) / cfg.horizontal_scale)
        origin_z = np.max(hf[x1:x2, y1:y2]) * cfg.vertical_scale
    origin = np.array([cfg.size[0] / 2 + origin_x_offset, cfg.size[1] / 2, origin_z])
    return [mesh], origin


@configclass
class WMPGo1TerrainCfg(HfTerrainBaseCfg):
    """Configuration for :func:`wmp_go1_terrain`."""

    function = wmp_go1_terrain

    kind: str = "rough_flat"
    """WMP terrain type, one of the keys of :data:`TERRAIN_PROPORTIONS`."""

    num_levels: int = 10
    """Number of curriculum rows; the difficulty is snapped to ``row / num_levels`` as in WMP."""


def wmp_go1_terrain_cfg(num_rows: int = 10, num_cols: int = 15) -> TerrainGeneratorCfg:
    """WMP ``wmp_go1`` terrain generator: 8 x 8 m tiles, trimesh with a 0.75 slope threshold."""
    return TerrainGeneratorCfg(
        seed=42,
        size=(8.0, 8.0),
        border_width=25.0,
        num_rows=num_rows,
        num_cols=num_cols,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        curriculum=True,
        use_cache=False,
        sub_terrains={
            name: WMPGo1TerrainCfg(kind=name, proportion=p, num_levels=num_rows)
            for name, p in TERRAIN_PROPORTIONS.items()
        },
    )
