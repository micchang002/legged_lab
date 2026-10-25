# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Expose real consecutive AMP states, including terminal states before auto-reset.

Also applies WMP's ``only_positive_rewards``: when ``cfg.only_positive_rewards`` is set, the summed task reward of
each step is clipped at zero before it is returned (the AMP style reward is added afterwards by the algorithm).
"""

import torch

from isaaclab.envs import ManagerBasedRLEnv

from .amp import MOTION_JOINTS, motion_observation


class Go2HIMAMPEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, **kwargs):
        self._amp_in_step = False
        self._amp_terminal = None
        super().__init__(cfg, **kwargs)
        self.amp_motion_joints = list(getattr(cfg, "amp_motion_joints", MOTION_JOINTS))
        self._amp_joint_ids, names = self.scene["robot"].find_joints(self.amp_motion_joints, preserve_order=True)
        if names != self.amp_motion_joints:
            raise ValueError(f"WMP AMP needs the 12 leg joints in motion order {self.amp_motion_joints}, got {names}")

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
