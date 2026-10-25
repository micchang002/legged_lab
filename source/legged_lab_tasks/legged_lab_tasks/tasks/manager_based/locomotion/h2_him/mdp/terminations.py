# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Termination functions for the Unitree H2 HIM environment."""

from __future__ import annotations

import math
import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def base_tilt(
    env: ManagerBasedRLEnv,
    max_roll_deg: float = 45.0,
    max_pitch_deg: float = 45.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate when the root body's world roll or pitch exceeds ``max_roll_deg`` / ``max_pitch_deg`` (either sign)."""
    asset: Articulation = env.scene[asset_cfg.name]
    roll, pitch, _ = math_utils.euler_xyz_from_quat(asset.data.root_quat_w)
    roll, pitch = math_utils.wrap_to_pi(roll), math_utils.wrap_to_pi(pitch)
    return (roll.abs() > math.radians(max_roll_deg)) | (pitch.abs() > math.radians(max_pitch_deg))
