# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Action terms shared by the locomotion tasks."""

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class DelayedJointPositionAction(JointPositionAction):
    """Joint position action with WMP's action latency.

    At every policy step, a latency of ``L`` physics steps is sampled from :attr:`DelayedJointPositionActionCfg.
    latency_substeps` (one value for all envs, as in WMP). The first ``L`` physics steps of the policy step keep the
    previous joint position targets, the remaining ones apply the new targets. After a reset, the previous targets are
    those of a zero action (the default joint positions with ``use_default_offset``).
    """

    cfg: DelayedJointPositionActionCfg

    def __init__(self, cfg: DelayedJointPositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        # targets of a zero action, so that the first policy step can fall back to them
        self._processed_actions = torch.zeros_like(self._processed_actions) + self._offset
        self._prev_processed_actions = self._processed_actions.clone()
        self._latency = 0
        self._substep = 0

    def process_actions(self, actions: torch.Tensor):
        self._prev_processed_actions[:] = self._processed_actions
        super().process_actions(actions)
        low, high = self.cfg.latency_substeps
        self._latency = int(torch.randint(low, high + 1, (1,)).item())
        self._substep = 0

    def apply_actions(self):
        targets = self._prev_processed_actions if self._substep < self._latency else self._processed_actions
        self._asset.set_joint_position_target(targets, joint_ids=self._joint_ids)
        self._substep += 1

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        offset = self._offset[env_ids] if isinstance(self._offset, torch.Tensor) else self._offset
        self._processed_actions[env_ids] = offset


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    """Configuration for :class:`DelayedJointPositionAction`."""

    class_type: type = DelayedJointPositionAction

    latency_substeps: tuple[int, int] = (0, 0)
    """Range (inclusive) of the number of physics steps the new targets are delayed by, sampled every policy step."""
