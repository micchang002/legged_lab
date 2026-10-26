# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Actuator models that are not part of Isaac Lab.

The following models are available:

* :class:`NoisyIdealPDActuatorCfg`: ideal PD actuator whose torques are scaled by a random motor strength at every
  physics step (WMP / legged_gym ``randomize_motor_strength``).
"""

from __future__ import annotations

import torch

from isaaclab.actuators import IdealPDActuator, IdealPDActuatorCfg
from isaaclab.utils import configclass
from isaaclab.utils.types import ArticulationActions


class NoisyIdealPDActuator(IdealPDActuator):
    """:class:`~isaaclab.actuators.IdealPDActuator` with per-step motor-strength noise.

    The PD torque is clipped to the effort limit as usual, then every joint torque of every env is multiplied by a
    factor sampled from :attr:`NoisyIdealPDActuatorCfg.strength_range` at every physics step, as in WMP's
    ``randomize_motor_strength`` (so the applied torque can exceed the effort limit by the strength factor).
    """

    cfg: NoisyIdealPDActuatorCfg

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        control_action = super().compute(control_action, joint_pos, joint_vel)
        low, high = self.cfg.strength_range
        if (low, high) != (1.0, 1.0):
            self.applied_effort = self.applied_effort * torch.empty_like(self.applied_effort).uniform_(low, high)
            control_action.joint_efforts = self.applied_effort
        return control_action


@configclass
class NoisyIdealPDActuatorCfg(IdealPDActuatorCfg):
    """Configuration for :class:`NoisyIdealPDActuator`."""

    class_type: type = NoisyIdealPDActuator

    strength_range: tuple[float, float] = (1.0, 1.0)
    """Range of the motor-strength factor, sampled per env, joint and physics step."""
