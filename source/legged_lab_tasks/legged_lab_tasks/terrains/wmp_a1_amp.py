# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terrain curriculum of the WMP ``a1_amp`` task (``WMP/legged_gym/utils/terrain.py``).

WMP builds a 10 x 20 grid of 8 x 8 m tiles. Each column holds one terrain type, chosen by the column index from
``terrain_proportions = [wave 0.0, slope 0.05, stairs up 0.15, stairs down 0.15, discrete 0.0, gap 0.25, pit 0.25,
tilt 0.05, crawl 0.05, rough flat 0.05]``. The difficulty of row ``i`` is ``i / num_rows``. Isaac Lab assigns columns
with the same ``col / num_cols + 0.001 < cumsum(proportions)`` rule, so the column layout matches WMP. The
zero-proportion types (wave, discrete) are left out.

Notes on the port:

- WMP's single slope column falls in the lower half of the slope proportion, so its slope is negated
  (an inverted pyramid). Stairs *up* use a negative step height (robot starts in the pit and climbs out), stairs
  *down* a positive one.
- Isaac Lab's height-field wrapper keeps a one-pixel zero border around each tile, and adds a random offset to the
  row difficulty. The difficulty is snapped back to ``floor(difficulty * num_levels) / num_levels`` as in WMP.
- Tilt and crawl add box meshes on flat ground, as WMP does with its extra trimeshes. WMP adds the crawl bar twice at
  the same pose; it is added once here.
- Geometry uses WMP's A1 dimensions unchanged (e.g. tilt opening ``0.32 - 0.04 d`` m, crawl clearance
  ``0.35 - 0.15 d`` m). WMP's gaps are ``int(1.0 d / 0.1)`` cells, and the slope-threshold walls of the trimesh
  conversion make each one cell (0.1 m) wider than that. ``gap_range`` replaces them with exact, mesh-built gaps.
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy import interpolate

from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.terrains.height_field import HfTerrainBaseCfg
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.utils import configclass

TERRAIN_PROPORTIONS = {
    "slope": 0.05,
    "stairs_up": 0.15,
    "stairs_down": 0.15,
    "gap": 0.25,
    "pit": 0.25,
    "tilt": 0.05,
    "crawl": 0.05,
    "rough_flat": 0.05,
}
"""WMP ``a1_amp`` terrain proportions (the zero-proportion wave and discrete types are dropped)."""


##
# isaacgym ``terrain_utils`` ports (operate in place on an int16 height field in vertical-scale units), also used by
# the H2 terrains
##


def random_uniform(hf: np.ndarray, cfg: HfTerrainBaseCfg, min_height=-0.05, max_height=0.05, step=0.005,
                   downsampled_scale=0.2):
    width, length = hf.shape
    heights = np.arange(int(min_height / cfg.vertical_scale), int(max_height / cfg.vertical_scale)
                        + int(step / cfg.vertical_scale), int(step / cfg.vertical_scale))
    coarse = np.random.choice(heights, (int(width * cfg.horizontal_scale / downsampled_scale),
                                        int(length * cfg.horizontal_scale / downsampled_scale)))
    x = np.linspace(0, width * cfg.horizontal_scale, coarse.shape[0])
    y = np.linspace(0, length * cfg.horizontal_scale, coarse.shape[1])
    func = interpolate.RegularGridInterpolator((x, y), coarse, method="linear")
    xx, yy = np.meshgrid(np.linspace(0, width * cfg.horizontal_scale, width),
                         np.linspace(0, length * cfg.horizontal_scale, length), indexing="ij")
    hf += np.rint(func(np.stack((xx, yy), axis=-1))).astype(np.int16)


def pyramid_sloped(hf: np.ndarray, cfg: HfTerrainBaseCfg, slope: float, platform_size: float):
    width, length = hf.shape
    cx, cy = width // 2, length // 2
    xx = ((cx - np.abs(cx - np.arange(width))) / cx).reshape(width, 1)
    yy = ((cy - np.abs(cy - np.arange(length))) / cy).reshape(1, length)
    max_height = int(slope * (cfg.horizontal_scale / cfg.vertical_scale) * (width / 2))
    hf += (max_height * xx * yy).astype(np.int16)
    platform = int(platform_size / cfg.horizontal_scale / 2)
    z = hf[width // 2 - platform, length // 2 - platform]
    np.clip(hf, min(z, 0), max(z, 0), out=hf)


def pyramid_stairs(hf: np.ndarray, cfg: HfTerrainBaseCfg, step_width: float, step_height: float,
                   platform_size: float):
    step_width = int(step_width / cfg.horizontal_scale)
    step_height = int(step_height / cfg.vertical_scale)
    platform = int(platform_size / cfg.horizontal_scale)
    height, x0, y0 = 0, 0, 0
    x1, y1 = hf.shape
    while (x1 - x0) > platform and (y1 - y0) > platform:
        x0, x1, y0, y1 = x0 + step_width, x1 - step_width, y0 + step_width, y1 - step_width
        height += step_height
        hf[x0:x1, y0:y1] = height


def _gap(hf: np.ndarray, cfg: HfTerrainBaseCfg, gap_size: float):
    """WMP ``gap_terrain``: a 1-2 m wide strip along x with a 3 m centre platform and a gap on each side."""
    gap = int(gap_size / cfg.horizontal_scale)
    cx, cy = hf.shape[0] // 2, hf.shape[1] // 2
    x1 = int(cx - 1 / cfg.horizontal_scale)
    x2 = int(cx + 2 / cfg.horizontal_scale)
    half_width = (1 + 1.0 * np.random.random()) / 2
    y1 = int(cy - half_width / cfg.horizontal_scale)
    y2 = int(cy + half_width / cfg.horizontal_scale)
    hf[:, :] = -1000
    hf[gap:x1 - gap, y1:y2] = 0
    hf[x1:x2, y1:y2] = 0
    hf[x2 + gap:, y1:y2] = 0


def _pit(hf: np.ndarray, cfg: HfTerrainBaseCfg, depth: float):
    """WMP ``climb_terrain``: two full-width raised blocks at x = 1 m and x = 6 m."""
    depth = int(depth / cfg.vertical_scale)
    x1 = int(1 / cfg.horizontal_scale)
    x2 = int((1 + 1.0 + 0.2 * np.random.random()) / cfg.horizontal_scale)
    x3 = int(6 / cfg.horizontal_scale)
    x4 = int((6 + 1.0 + 0.2 * np.random.random()) / cfg.horizontal_scale)
    hf[x1:x2, :] = depth
    hf[x3:x4, :] = depth


def _level(difficulty: float, cfg: WMPTerrainCfg) -> float:
    return min(cfg.num_levels - 1, int(difficulty * cfg.num_levels)) / cfg.num_levels


def _platform(x0: float, x1: float, y0: float, y1: float, rough: np.ndarray, cfg: HfTerrainBaseCfg,
              floor: float) -> trimesh.Trimesh:
    """Platform over ``[x0, x1] x [y0, y1]`` with vertical sides down to ``floor``; its top follows the tile height
    field ``rough`` (vertical-scale units, nearest cell) on a grid of about ``horizontal_scale``."""
    hs = cfg.horizontal_scale
    xs = np.linspace(x0, x1, max(2, round((x1 - x0) / hs) + 1))
    ys = np.linspace(y0, y1, max(2, round((y1 - y0) / hs) + 1))
    ix = np.clip((xs / hs).astype(int), 0, rough.shape[0] - 1)
    iy = np.clip((ys / hs).astype(int), 0, rough.shape[1] - 1)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    top = np.stack([xx, yy, rough[np.ix_(ix, iy)] * cfg.vertical_scale], -1).reshape(-1, 3)
    idx = np.arange(len(xs) * len(ys)).reshape(len(xs), len(ys))
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    faces = [np.stack([a, b, c], 1), np.stack([a, c, d], 1)]
    # sides: the closed boundary loop of the top, joined to a copy of it at the floor
    ring = np.concatenate([idx[:, 0], idx[-1, 1:], idx[-2::-1, -1], idx[0, -2:0:-1]])
    bottom = top[ring] * [1.0, 1.0, 0.0] + [0.0, 0.0, floor]
    r, r_next = ring, np.roll(ring, -1)
    b = len(top) + np.arange(len(ring))
    b_next = np.roll(b, -1)
    faces += [np.stack([r, b, b_next], 1), np.stack([r, b_next, r_next], 1)]
    return trimesh.Trimesh(np.concatenate([top, bottom]), np.concatenate(faces))


def _gap_tile(difficulty: float, cfg: WMPTerrainCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """WMP ``gap_terrain`` layout with exact gap widths from ``cfg.gap_range`` (linear over the levels).

    The 1-2 m wide strip is three rough platforms over a floor 5 m down (WMP's -1000 height): the start platform,
    WMP's 3 m middle platform at x = 3-6 m (the spawn area) and the end platform up to the tile edge, separated by
    gaps of the level's width, with one more gap at the tile start. Built as meshes rather than a height field, so
    the gaps are not rounded to the 0.1 m grid (where the slope-threshold walls also make each gap one cell wider).
    """
    level = min(cfg.num_levels - 1, int(difficulty * cfg.num_levels))
    low, high = cfg.gap_range
    gap = low + (high - low) * level / max(cfg.num_levels - 1, 1)
    length, width = cfg.size
    hs, floor = cfg.horizontal_scale, -1000 * cfg.vertical_scale
    rough = np.zeros((round(length / hs), round(width / hs)), np.int16)
    random_uniform(rough, cfg)
    half_width = (1 + 1.0 * np.random.random()) / 2
    y0, y1 = width / 2 - half_width, width / 2 + half_width
    middle = (length / 2 - 1.0, length / 2 + 2.0)
    if middle[0] - 2 * gap <= 0 or middle[1] + gap >= length:
        raise ValueError(f"Gap of {gap} m does not fit the {length} m WMP gap tile.")
    meshes = [
        _box((length, width, 1.0), (length / 2, width / 2, floor - 0.5)),
        _platform(gap, middle[0] - gap, y0, y1, rough, cfg, floor),
        _platform(*middle, y0, y1, rough, cfg, floor),
        _platform(middle[1] + gap, length, y0, y1, rough, cfg, floor),
    ]
    # spawn height: highest point of the strip within 1 m of the tile centre (as the height-field wrapper does)
    x_c, y_c = slice(round((length / 2 - 1) / hs), round((length / 2 + 1) / hs)), slice(
        max(round((width / 2 - 1) / hs), int(y0 / hs)), min(round((width / 2 + 1) / hs), int(y1 / hs) + 1)
    )
    origin = np.array([length / 2, width / 2, rough[x_c, y_c].max() * cfg.vertical_scale])
    return meshes, origin


@height_field_to_mesh
def _wmp_height_field(difficulty: float, cfg: WMPTerrainCfg) -> np.ndarray:
    d = _level(difficulty, cfg)
    hf = np.zeros((round(cfg.size[0] / cfg.horizontal_scale), round(cfg.size[1] / cfg.horizontal_scale)), np.int16)
    if cfg.kind == "slope":
        pyramid_sloped(hf, cfg, slope=-0.4 * d, platform_size=3.0)
        random_uniform(hf, cfg)
    elif cfg.kind in ("stairs_up", "stairs_down"):
        step_height = 0.05 + 0.18 * d
        pyramid_stairs(hf, cfg, step_width=0.30 + np.random.random() * 0.04,
                       step_height=-step_height if cfg.kind == "stairs_up" else step_height, platform_size=3.0)
    elif cfg.kind == "gap":
        _gap(hf, cfg, gap_size=1.0 * d)
        random_uniform(hf, cfg)
    elif cfg.kind == "pit":
        _pit(hf, cfg, depth=0.6 * d)
        random_uniform(hf, cfg)
    elif cfg.kind in ("rough_flat",):
        random_uniform(hf, cfg)
    elif cfg.kind not in ("tilt", "crawl"):
        raise ValueError(f"Unknown WMP terrain kind: {cfg.kind}")
    return hf


def _box(size, center) -> trimesh.Trimesh:
    return trimesh.creation.box(size, trimesh.transformations.translation_matrix(center))


def wmp_terrain(difficulty: float, cfg: WMPTerrainCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """One WMP ``a1_amp`` tile: the height field plus the tilt/crawl boxes."""
    if cfg.kind == "gap" and cfg.gap_range is not None:
        return _gap_tile(difficulty, cfg)
    meshes, origin = _wmp_height_field(difficulty, cfg)
    d = _level(difficulty, cfg)
    length, width = cfg.size
    cx, cy = length / 2, width / 2
    if cfg.kind == "tilt":
        # Two gates at x = +-2 m from the centre; each leaves an opening of tilt_width in the middle.
        opening = 0.32 - 0.04 * d
        box_x = 0.4 + 0.4 * np.random.random()
        wall = (width - opening) / 2
        for sx in (1, -1):
            for sy in (1, -1):
                center = (cx + sx * (2 + box_x / 2), cy + sy * (opening / 2 + wall / 2), 0.5)
                meshes.append(_box((box_x, wall, 1.0), center))
    elif cfg.kind == "crawl":
        clearance = 0.35 - 0.15 * d
        box_x = 0.2 + 0.2 * np.random.random()
        meshes.append(_box((box_x, width, 1.0), (cx + 2 + box_x / 2, cy, clearance + 0.5)))
    return meshes, origin


@configclass
class WMPTerrainCfg(HfTerrainBaseCfg):
    function = wmp_terrain
    kind: str = "rough_flat"
    num_levels: int = 10
    """Number of curriculum rows; the difficulty is snapped to ``row / num_levels`` as in WMP."""
    gap_range: tuple[float, float] | None = None
    """Gap tiles only: (first-level, last-level) gap width (m), linear over the levels and exact (see
    :func:`_gap_tile`). ``None`` keeps WMP's ``1.0 * difficulty`` height-field gaps."""


def wmp_terrain_cfg(
    num_rows: int = 10,
    num_cols: int = 20,
    proportions: dict[str, float] | None = None,
    gap_range: tuple[float, float] | None = None,
) -> TerrainGeneratorCfg:
    """WMP ``a1_amp`` terrain generator: 8 x 8 m tiles, trimesh with a 0.75 slope threshold, 25 m border.

    ``proportions`` maps terrain kinds (keys of :data:`TERRAIN_PROPORTIONS`) to their share of the columns (normalized
    by the generator); default: WMP's :data:`TERRAIN_PROPORTIONS`. ``gap_range`` sets the gap widths of the gap tiles
    (see :attr:`WMPTerrainCfg.gap_range`).
    """
    proportions = TERRAIN_PROPORTIONS if proportions is None else proportions
    unknown = set(proportions) - set(TERRAIN_PROPORTIONS)
    if unknown:
        raise ValueError(f"Unknown WMP terrain kinds {sorted(unknown)}. Available: {list(TERRAIN_PROPORTIONS)}.")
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
            name: WMPTerrainCfg(kind=name, proportion=float(p), num_levels=num_rows, gap_range=gap_range)
            for name, p in proportions.items()
        },
    )
