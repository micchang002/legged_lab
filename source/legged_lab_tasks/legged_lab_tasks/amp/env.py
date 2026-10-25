# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Environments that expose the AMP transitions of every step to the AMP algorithms (:mod:`legged_lab_tasks.rl`).

- :class:`AMPEnv` returns ``extras["amp_obs"]``: real consecutive AMP states of the joints ``cfg.amp_motion_joints``,
  including terminal states before auto-reset. It also applies WMP's ``only_positive_rewards``: when
  ``cfg.only_positive_rewards`` is set, the summed task reward of each step is clipped at zero before it is returned
  (the AMP style reward is added afterwards by the algorithm).
- :class:`ConditionalAMPEnv` also returns ``extras["amp_class"]``: the index (in ``cfg.amp_motion_classes``) of the
  motion class of the robot's terrain column, given by ``cfg.amp_terrain_classes`` (``cfg.amp_default_class`` on
  unlisted terrains or without a terrain curriculum). Terrain columns never change during training (the curriculum
  only moves robots between levels), so the labels are computed once.
"""

import torch

from isaaclab.envs import ManagerBasedRLEnv

from ..mdp.terrain_masks import terrain_column_mask
from .motion import motion_observation


class AMPEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, **kwargs):
        self._amp_in_step = False
        self._amp_terminal = None
        super().__init__(cfg, **kwargs)
        self.amp_motion_joints = list(cfg.amp_motion_joints)
        self._amp_joint_ids, names = self.scene["robot"].find_joints(self.amp_motion_joints, preserve_order=True)
        if names != self.amp_motion_joints:
            raise ValueError(f"AMP needs the joints in motion order {self.amp_motion_joints}, got {names}")

    def amp_observation(self):
        return motion_observation(self.scene["robot"].data, self._amp_joint_ids)

    def _reset_idx(self, env_ids):
        if self._amp_in_step and len(env_ids):
            self._amp_terminal = (env_ids.clone(), self.amp_observation()[env_ids].clone())
        super()._reset_idx(env_ids)

    def step(self, action):
        before = self.amp_observation()
        self._amp_terminal = None
        self._amp_in_step = True
        try:
            obs, reward, terminated, truncated, extras = super().step(action)
            if getattr(self.cfg, "only_positive_rewards", False):
                reward.clamp_(min=0.0)
        finally:
            self._amp_in_step = False
        after = self.amp_observation()
        if self._amp_terminal is not None:
            ids, terminal = self._amp_terminal
            after[ids] = terminal
        extras["amp_obs"] = torch.cat((before, after), -1)
        return obs, reward, terminated, truncated, extras


class ConditionalAMPEnv(AMPEnv):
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
            # No terrain columns (e.g. a flat task): every robot gets the default class.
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
