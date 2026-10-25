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

    The sub-terrain of an env is resolved from its terrain column (:attr:`TerrainImporter.terrain_types`), which is only
    well defined for a curriculum-based terrain generator. Otherwise the dedicated ranges are not applied.
    """

    cfg: TerrainAwareVelocityCommandCfg

    def __init__(self, cfg: TerrainAwareVelocityCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._terrain = env.scene.terrain
        self._restricted_cols = self._resolve_restricted_columns()
        self.is_restricted_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _resolve_restricted_columns(self) -> torch.Tensor | None:
        """Return a boolean mask over terrain columns that hold one of the selected sub-terrains (or None)."""
        gen_cfg = self._terrain.cfg.terrain_generator
        if gen_cfg is None or not gen_cfg.curriculum or self._terrain.terrain_types is None:
            logger.warning(
                "TerrainAwareVelocityCommand: terrain columns are only mapped to sub-terrains for a curriculum-based"
                " terrain generator. The terrain-specific command ranges are disabled."
            )
            return None
        names = list(gen_cfg.sub_terrains.keys())
        unknown = set(self.cfg.terrain_names) - set(names)
        if unknown:
            raise ValueError(f"TerrainAwareVelocityCommand: unknown sub-terrains {unknown}. Available: {names}.")
        # Same column -> sub-terrain assignment as `TerrainGenerator._generate_curriculum_terrains`.
        proportions = np.array([sub_cfg.proportion for sub_cfg in gen_cfg.sub_terrains.values()])
        cum_proportions = np.cumsum(proportions / np.sum(proportions))
        restricted = [
            names[np.min(np.where(col / gen_cfg.num_cols + 0.001 < cum_proportions)[0])] in self.cfg.terrain_names
            for col in range(gen_cfg.num_cols)
        ]
        return torch.tensor(restricted, dtype=torch.bool, device=self.device)

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        if self._restricted_cols is None:
            return
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        restricted = self._restricted_cols[self._terrain.terrain_types[env_ids]]
        self.is_restricted_env[env_ids] = restricted
        ids = env_ids[restricted]
        if len(ids) == 0:
            return
        ranges = self.cfg.terrain_ranges
        r = torch.empty(len(ids), device=self.device)
        self.vel_command_b[ids, 0] = r.uniform_(*ranges.lin_vel_x)
        self.vel_command_b[ids, 1] = r.uniform_(*ranges.lin_vel_y)
        self.vel_command_b[ids, 2] = r.uniform_(*ranges.ang_vel_z)
        if self.cfg.heading_command and ranges.heading is not None:
            self.heading_target[ids] = r.uniform_(*ranges.heading)
            self.is_heading_env[ids] = True
        self.is_standing_env[ids] = False

    def _update_command(self):
        super()._update_command()
        ids = self.is_restricted_env.nonzero(as_tuple=False).flatten()
        self.vel_command_b[ids, 2] = torch.clip(self.vel_command_b[ids, 2], *self.cfg.terrain_ranges.ang_vel_z)


@configclass
class TerrainAwareVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for :class:`TerrainAwareVelocityCommand`."""

    class_type: type = TerrainAwareVelocityCommand

    terrain_names: list[str] = MISSING
    """Names of the sub-terrains (keys of the terrain generator's ``sub_terrains``) that use :attr:`terrain_ranges`."""

    @configclass
    class TerrainRanges:
        """Uniform sampling ranges for envs spawned on the selected sub-terrains."""

        lin_vel_x: tuple[float, float] = MISSING
        lin_vel_y: tuple[float, float] = MISSING
        ang_vel_z: tuple[float, float] = MISSING
        heading: tuple[float, float] | None = None
        """Heading target range (rad, world frame). If None, the regular heading sampling is kept."""

    terrain_ranges: TerrainRanges = MISSING
    """Sampling ranges for envs spawned on the selected sub-terrains."""
