# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Expose consecutive AMP states (including terminal states before auto-reset) and each robot's AMP motion class.

The Go2 HIM environment already reads AMP states in ``cfg.amp_motion_joints`` order. On top of it, every step returns
``extras["amp_class"]``: the index (in ``cfg.amp_motion_classes``) of the motion class of the robot's terrain column,
given by ``cfg.amp_terrain_classes``. Terrain columns never change during training (the curriculum only moves robots
between levels), so the labels are computed once.
"""

import torch

from ..go2_him.amp_env import Go2HIMAMPEnv
from ..go2_him.mdp.terrain_masks import terrain_column_mask


class H2HIMAMPEnv(Go2HIMAMPEnv):
    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        self.amp_motion_classes = list(cfg.amp_motion_classes)
        self.amp_class = self._terrain_motion_classes()

    def _terrain_motion_classes(self) -> torch.Tensor:
        names = self.amp_motion_classes
        unknown = {self.cfg.amp_default_class, *self.cfg.amp_terrain_classes.values()} - set(names)
        if unknown:
            raise ValueError(f"AMP terrain classes {sorted(unknown)} are not in amp_motion_classes {names}")
        class_ids = torch.full((self.num_envs,), names.index(self.cfg.amp_default_class), device=self.device)
        generator = self.scene.terrain.cfg.terrain_generator
        if generator is None or not generator.curriculum:
            # No terrain columns (e.g. the flat task): every robot gets the default class.
            return class_ids
        terrain_names = set(generator.sub_terrains)
        for terrain, motion in self.cfg.amp_terrain_classes.items():
            if terrain in terrain_names:
                mask = terrain_column_mask(self, (terrain,))[self.scene.terrain.terrain_types]
                class_ids[mask] = names.index(motion)
        return class_ids

    def step(self, action):
        obs, reward, terminated, truncated, extras = super().step(action)
        extras["amp_class"] = self.amp_class
        return obs, reward, terminated, truncated, extras
