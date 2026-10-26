# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Command generators shared by the locomotion tasks."""

from __future__ import annotations

import logging
import numpy as np
import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

logger = logging.getLogger(__name__)


class TerrainAwareVelocityCommand(UniformVelocityCommand):
    """Uniform velocity command with dedicated sampling ranges for robots spawned on selected sub-terrains.

    Envs whose terrain column belongs to one of :attr:`TerrainAwareVelocityCommandCfg.terrain_names` (e.g. gap and
    high-platform tracks, which can only be crossed by moving forward) always get a moving command sampled from
    :attr:`TerrainAwareVelocityCommandCfg.terrain_ranges`: they are never standing envs, their heading target is sampled
    from the dedicated ``heading`` range (if set, e.g. along the track), and their yaw rate (sampled or derived from the
    heading error) is clipped to the dedicated ``ang_vel_z`` range. All other envs use the regular sampling of
    :class:`~isaaclab.envs.mdp.UniformVelocityCommand`.

    Envs on :attr:`TerrainAwareVelocityCommandCfg.free_yaw_terrain_names` (e.g. flat ground) are never heading envs:
    they keep the yaw rate sampled from the regular ``ranges.ang_vel_z`` for the whole resampling interval, so the
    policy also learns to follow a sustained yaw-rate command (WMP ``a1_amp`` on its rough-flat terrain).

    With :attr:`TerrainAwareVelocityCommandCfg.min_lin_vel_norm`, xy velocity commands below that norm are set to zero
    when sampled, while the yaw-rate command is kept (WMP ``a1_amp``: commands under 0.2 m/s become "stand").

    The sub-terrain of an env is resolved from its terrain column (:attr:`TerrainImporter.terrain_types`), which is only
    well defined for a curriculum-based terrain generator. Otherwise the dedicated ranges are not applied.
    """

    cfg: TerrainAwareVelocityCommandCfg

    def __init__(self, cfg: TerrainAwareVelocityCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._terrain = env.scene.terrain
        if cfg.terrain_names and cfg.terrain_ranges is None:
            raise ValueError("TerrainAwareVelocityCommand: terrain_ranges is required when terrain_names is set.")
        overlap = set(cfg.terrain_names) & set(cfg.free_yaw_terrain_names)
        if overlap:
            raise ValueError(
                f"TerrainAwareVelocityCommand: {overlap} in both terrain_names and free_yaw_terrain_names."
            )
        self._restricted_cols = self._resolve_columns(cfg.terrain_names)
        self._free_yaw_cols = self._resolve_columns(cfg.free_yaw_terrain_names)
        self.is_restricted_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _resolve_columns(self, terrain_names: list[str]) -> torch.Tensor | None:
        """Return a boolean mask over terrain columns that hold one of ``terrain_names`` (or None)."""
        if not terrain_names:
            return None
        gen_cfg = self._terrain.cfg.terrain_generator
        if gen_cfg is None or not gen_cfg.curriculum or self._terrain.terrain_types is None:
            logger.warning(
                "TerrainAwareVelocityCommand: terrain columns are only mapped to sub-terrains for a curriculum-based"
                " terrain generator. The terrain-specific commands are disabled."
            )
            return None
        names = list(gen_cfg.sub_terrains.keys())
        unknown = set(terrain_names) - set(names)
        if unknown:
            raise ValueError(f"TerrainAwareVelocityCommand: unknown sub-terrains {unknown}. Available: {names}.")
        # Same column -> sub-terrain assignment as `TerrainGenerator._generate_curriculum_terrains`.
        proportions = np.array([sub_cfg.proportion for sub_cfg in gen_cfg.sub_terrains.values()])
        cum_proportions = np.cumsum(proportions / np.sum(proportions))
        selected = [
            names[np.min(np.where(col / gen_cfg.num_cols + 0.001 < cum_proportions)[0])] in terrain_names
            for col in range(gen_cfg.num_cols)
        ]
        return torch.tensor(selected, dtype=torch.bool, device=self.device)

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if self._free_yaw_cols is not None:
            # keep the yaw rate sampled from `ranges.ang_vel_z` instead of deriving it from a heading target
            free_yaw = self._free_yaw_cols[self._terrain.terrain_types[env_ids]]
            self.is_heading_env[env_ids[free_yaw]] = False
        if self._restricted_cols is not None:
            restricted = self._restricted_cols[self._terrain.terrain_types[env_ids]]
            self.is_restricted_env[env_ids] = restricted
            ids = env_ids[restricted]
            if len(ids) > 0:
                ranges = self.cfg.terrain_ranges
                r = torch.empty(len(ids), device=self.device)
                self.vel_command_b[ids, 0] = r.uniform_(*ranges.lin_vel_x)
                self.vel_command_b[ids, 1] = r.uniform_(*ranges.lin_vel_y)
                self.vel_command_b[ids, 2] = r.uniform_(*ranges.ang_vel_z)
                if self.cfg.heading_command and ranges.heading is not None:
                    self.heading_target[ids] = r.uniform_(*ranges.heading)
                    self.is_heading_env[ids] = True
                self.is_standing_env[ids] = False
        if self.cfg.min_lin_vel_norm > 0.0:
            small = torch.linalg.norm(self.vel_command_b[env_ids, :2], dim=1) < self.cfg.min_lin_vel_norm
            self.vel_command_b[env_ids[small], :2] = 0.0

    def _update_command(self):
        super()._update_command()
        if self._restricted_cols is None:
            return
        ids = self.is_restricted_env.nonzero(as_tuple=False).flatten()
        self.vel_command_b[ids, 2] = torch.clip(self.vel_command_b[ids, 2], *self.cfg.terrain_ranges.ang_vel_z)


@configclass
class TerrainAwareVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for :class:`TerrainAwareVelocityCommand`."""

    class_type: type = TerrainAwareVelocityCommand

    terrain_names: list[str] = []
    """Names of the sub-terrains (keys of the terrain generator's ``sub_terrains``) that use :attr:`terrain_ranges`."""

    @configclass
    class TerrainRanges:
        """Uniform sampling ranges for envs spawned on the selected sub-terrains."""

        lin_vel_x: tuple[float, float] = MISSING
        lin_vel_y: tuple[float, float] = MISSING
        ang_vel_z: tuple[float, float] = MISSING
        heading: tuple[float, float] | None = None
        """Heading target range (rad, world frame). If None, the regular heading sampling is kept."""

    terrain_ranges: TerrainRanges | None = None
    """Sampling ranges for envs spawned on the selected sub-terrains (required if :attr:`terrain_names` is set)."""

    free_yaw_terrain_names: list[str] = []
    """Sub-terrains whose envs are never heading envs: they follow the yaw rate sampled from ``ranges.ang_vel_z`` for
    the whole resampling interval. Must not overlap :attr:`terrain_names`."""

    min_lin_vel_norm: float = 0.0
    """xy velocity commands with a smaller norm are set to zero when sampled (the yaw-rate command is kept). 0 disables
    it."""
